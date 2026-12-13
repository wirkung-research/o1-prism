/* Build a lexical join index from real PRSM01 edge endpoints. An overlap
   is evidence of a shared identifier, never of semantic implication. */
static unsigned wordpos(const Live *l,const char *s){
    unsigned h=pc_fnv1a64(s,strlen(s))&4095;
    while(l->index[h]&&strcmp(l->words[l->index[h]-1],s))h=(h+1)&4095;
    return h;
}
static void index_code(PrismOrganism *o){
    Live *l=o->live;
    char path[768];
    const char *repo=getenv("PRISM_UNIFIED_HOME");
    const char *g=getenv("PRISM_CODE_GRAPH");
    snprintf(path,sizeof path,"%s/donor/code.tsv",repo?repo:PRISM_HOME);
    FILE *f=fopen(g?g:path,"r");
    if(!f)return;
    char line[1024];
    while(fgets(line,sizeof line,f)){
        char *p=line,*id=strsep(&p,"\t"),*from=strsep(&p,"\t"),*rel=strsep(&p,"\t"),*to=strsep(&p,"\n");
        if(!to||!*to||strlen(from)>92||strlen(to)>92||strlen(rel)>20)continue;
        l->loaded++;
        for(char *w=from;*w&&l->nwords<2048;){
            while(*w&&!isalpha((unsigned char)*w))w++;
            char *b=w;
            while(isalpha((unsigned char)*w))w++;
            int n=(int)(w-b);
            if(n<5||n>=32)continue;
            char term[32];
            for(int j=0;j<n;j++)term[j]=tolower((unsigned char)b[j]);
            term[n]=0;
            unsigned h=wordpos(l,term);if(l->index[h])continue;
            unsigned i=l->nwords++;l->index[h]=i+1;
            strcpy(l->words[i],term);strcpy(l->paths[i],from);strcpy(l->dest[i],to);
            strcpy(l->rel[i],rel);l->coid[i]=(unsigned)strtoul(id,NULL,10);
        }
    }
    fclose(f);
}
static int graph_text(const PrismOrganism *o,uint32_t sid,char *buf,unsigned cap){
    if(sid>=o->ym_n_str)return 0;
    unsigned s=o->ym_soffs[sid],e=o->ym_soffs[sid+1];
    if(e<=s+1||e-s>=cap||e>o->ym_soffs[o->ym_n_str])return 0;
    const unsigned char *p=(const unsigned char*)o->ym_spool+s;
    if(!isalnum(p[0]))return 0;
    for(unsigned i=0;i<e-s;i++)if(!isalnum(p[i])&&!strchr(" -_+",p[i]))return 0;
    memcpy(buf,p,e-s);buf[e-s]=0;
    return 1;
}
static int graph_link(const Live *l,const char *s){
    for(const char *w=s;*w;){
        while(*w&&!isalpha((unsigned char)*w))w++;
        const char *b=w;
        while(isalpha((unsigned char)*w))w++;
        int n=(int)(w-b);
        if(n<5||n>=32)continue;
        char word[32];
        for(int i=0;i<n;i++)word[i]=tolower((unsigned char)b[i]);
        word[n]=0;
        unsigned hit=l->index[wordpos(l,word)];
        if(hit)return hit-1;
    }
    return -1;
}
static int edge_at(const PrismOrganism *o,uint32_t idx,UEdge *e){
    const YmEdgeRaw *a=&o->ym_edges[idx];
    if(a->src>=o->ym_n_nodes||a->dst>=o->ym_n_nodes||a->src==a->dst)return 0;
    if(!graph_text(o,o->ym_nodes[a->src].name_sid,e->src,52)||
       !graph_text(o,o->ym_nodes[a->dst].name_sid,e->dst,52)||
       !graph_text(o,a->rel_sid,e->predicate,40)||strlen(e->src)<5||!isalpha((unsigned char)e->src[0])||!isalpha((unsigned char)e->dst[0])||strlen(e->dst)<3)return 0;
    const Live *l=o->live;
    int j=graph_link(l,e->dst);
    if(j<0)j=graph_link(l,e->src);
    if(j<0)return 0;
    e->root=idx;e->code=l->coid[j];e->kind=1;e->aux=a->src;e->target_id=a->dst;
    strcpy(e->term,l->words[j]);strcpy(e->codefrom,l->paths[j]);
    strcpy(e->codeto,l->dest[j]);strcpy(e->action,l->rel[j]);
    e->evidence=pc_fnv1a64(e,offsetof(UEdge,hits))^pc_fnv1a64(e->predicate,strlen(e->predicate));
    return 1;
}
static void mine_edges(IngestWorkerTask *t){
    const PrismOrganism *o=t->org;
    if(!o->ym_n_edges||!o->live->loaded)return;
    for(unsigned j=0;j<t->edge_count;j++){
        uint32_t i=(t->edge_start+j)%o->ym_n_edges;
        UEdge e={0};
        if(!edge_at(o,i,&e))continue;
        /* Prefer compact edges. Retain several per worker, all for a small shard. */
        if(t->nf<12)t->facts[t->nf++]=e;
        else{
            unsigned k=4+(i*2654435761u)%8;
            UEdge *old=t->facts+k;
            if(strlen(e.src)+strlen(e.dst)<strlen(old->src)+strlen(old->dst))*old=e;
        }
    }
    if(t->nf){
        UEdge *e=t->facts;
        PrismBridgeEntry *br=&t->bridge;
        t->has_bridge=1;br->active=1;br->kind=2;br->ymbig_node_id=e->aux;
        br->partner_id=e->code;br->moebius_u_q24=PRISM_Q24_ONE/2;
        uint32_t h=0;
        const YmSig16 *sig=o->ym_sigs+e->aux;
        for(int i=0;i<12;i++)h|=(sig->v[i]>0)<<i;
        const PrismMatrix384 *tile=o->ym_m384+(h>>6);
        for(int i=0;i<16;i++){
            uint64_t plane=sig->v[i]>0?tile->pos[i]:tile->neg[i];
            br->score+=1+((plane>>(h&63))&1);
        }
        snprintf(br->ymbig_kind,sizeof br->ymbig_kind,"edge-%u",e->root);
        snprintf(br->ymbig_title,sizeof br->ymbig_title,"%.50s %.38s %.50s",e->src,e->predicate,e->dst);
        snprintf(br->partner_prov,sizeof br->partner_prov,"prsm#%u:%s:%.70s",e->code,e->term,e->codefrom);
    }
}
static void learn_edges(PrismOrganism *,IngestWorkerTask *,unsigned);
