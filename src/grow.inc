/* Discourse is compiled from individual anchored edges. No question/answer
   pairs are supplied at ingestion. The second hop is chosen at read time. */
static intptr_t affinity(const PrismOrganism *o,const char *text){
    const PrismBrainImage *b=o->brain;
    const unsigned char *p=(const unsigned char*)text;
    int64_t s=0;unsigned n=0;
    while(p[0]&&p[1]){
        unsigned a=o->ascii_to_sym112[p[0]],v=o->ascii_to_sym112[p[1]];
        int d=pc_circ_delta112(b->map112.sym_to_pos[a],b->map112.sym_to_pos[v]);
        s+=((d>=-7&&d<=7)?32:0)+(b->map112.flux[a][v]!=0);
        n++;p++;
    }
    return s/(n?n:1);
}
static unsigned frame_admit(PrismOrganism *o,const UEdge *e){
    UState *s=&o->live->s;
    unsigned i=0;
    for(;i<s->ngram;i++)if(!strcmp(s->grammar[i].pred,e->predicate))break;
    if(i==GRAM_CAP)return UINT32_MAX;
    UGrammar *g=s->grammar+i;
    if(i==s->ngram){
        s->ngram++;
        strcpy(g->pred,e->predicate);
        /* Preserve the observed relation verbatim. Open text F30 merges noun
           spans, whereas the two graph endpoints give exact slot boundaries. */
        PrismF30Skeleton f={0};
        f.active=1;f.n_slots=2;f.count=1;f.f30_u_q24=PRISM_Q24_ONE/3;
        snprintf(f.pattern,sizeof f.pattern,"_ %s _",e->predicate);
        f.pat_hash=pc_fnv1a64(f.pattern,strlen(f.pattern));
        snprintf(f.sample_filler,sizeof f.sample_filler,"%.45s %.45s",e->src,e->dst);
        strcpy(g->pattern,f.pattern);
        g->skeleton=f.pat_hash;
        for(unsigned j=0;j<PRISM_MAX_F30_SKELETONS;j++){
            PrismF30Skeleton *f0=o->brain->f30_bank+j;
            if(f0->active&&f0->pat_hash==f.pat_hash)break;
            if(!f0->active){*f0=f;o->brain->n_f30_skeletons++;break;}
        }
    }
    g->count++;
    g->usage=uv_learn(g->usage,32768,g->count);
    return i;
}
static uint64_t edge_prefix(const UEdge *e,char buf[176],unsigned code){
    if(code)snprintf(buf,176,"%s\n",e->codefrom);
    else snprintf(buf,176,"%s\n",e->src);
    return pc_fnv1a64(buf,strlen(buf));
}
static void edge_body(const PrismOrganism *o,const UEdge *e,char buf[256],unsigned code){
    if(code)snprintf(buf,256,"%s %s %s",e->codefrom,e->action,e->codeto);
    else {
        const UGrammar *g=&o->live->s.grammar[e->kind];
        const char *pattern=g->pattern;
        for(unsigned j=0;j<PRISM_MAX_F30_SKELETONS;j++){
            const PrismF30Skeleton *f=&o->brain->f30_bank[j];
            if(f->active && f->n_slots==2 && f->pat_hash==g->skeleton && !strcmp(f->pattern,pattern)){
                pattern=f->pattern;break;
            }
        }
        size_t n=strlen(pattern);
        if(n<3||pattern[0]!='_'||pattern[n-1]!='_'){*buf=0;return;}
        snprintf(buf,256,"%s%.*s%s",e->src,(int)n-2,pattern+1,e->dst);
    }
}
static int read_edge(PrismOrganism *o,const UEdge *e,unsigned code,char text[512],PrismQVecGenReport *r){
    char prompt[176],expect[256];
    edge_body(o,e,expect,code);edge_prefix(e,prompt,code);
    uint64_t mask[PRISM_ORGAN_WORDS]={0};pc_bit_set(mask,e->organ+code);
    char out[512];
    /* Verification replay runs without the online hand-back. A chain has to be
       reproducible from the frozen organ alone, otherwise a learned binding
       could make the check pass for the wrong reason. */
    unsigned saved=o->live->flags;
    o->live->flags|=NO_ORGAN_READ;
    int rc=pc_generate_internal(o,mask,PRISM_MODE_CLIFFORD_WICK,prompt,0,64,240,out,sizeof out,NULL,r);
    o->live->flags=saved;
    if(rc)return -1;
    pc_trim_str(out,text,512);
    if(!code)snprintf(expect,sizeof expect,"%s %s %s",e->src,e->predicate,e->dst);
    return strcmp(expect,text)==0?0:-1;
}
static unsigned allocate_pair(PrismOrganism *o){
    for(unsigned j=LEARN_BASE;j+1<PRISM_MAX_ORGANS;j+=2)if(!o->organs[j].active&&!o->organs[j+1].active)return j;
    return 0;
}
static int grow_pair(PrismOrganism *o,UEdge *e){
    Live *l=o->live;
    unsigned base=allocate_pair(o);if(!base)return 0;
    e->organ=base;
    uint64_t step=e->evidence;
    char verified[2][512];
    for(int k=0;k<2;k++){
        char prompt[176],body[256],name[32];
        edge_prefix(e,prompt,k);edge_body(o,e,body,k);
        CauswtV8Atom atoms[256];
        unsigned n=pc_build_episode_atoms_c11(o,5u,3u,prompt,body,3200,305,atoms,256);
        snprintf(name,sizeof name,"G%08x_%d",(unsigned)step,k);
        if(n<2||n>=240||pc_organ_attach_atoms(o,base+k,name,5,256,1,1u<<k,atoms,n,NULL))return -1;
        PrismQVecGenReport r;
        if(read_edge(o,e,k,verified[k],&r)){
            o->organs[base+k].phase_sign=-1;
            o->brain->graveyard_kills++;
            o->brain->total_z_flips++;
            pc_organ_save_qvec(o,base+k);
            pc_rsi_bus_append_unlocked(o,"GRAPH_REJECT",n,name,base+k,-1,step);
            l->s.refused++;
            return -1;
        }
    }
    for(int k=0;k<2;k++){
        QVecOrgan *q=o->organs+base+k;
        if(pc_organ_save_qvec(o,base+k))return -1;
        pc_rsi_bus_append_unlocked(o,"GRAPH_ACCEPT",q->n_atoms,q->name,base+k,1,step);
        pc_entangle_on_raw(o->brain,896+k,base+k);

    }
    pc_entangle_on_raw(o->brain,base,base+1);
    pc_mrail_commit_unlocked(o->brain,3,33,base,e->root,step);
    l->s.accepted++;
    for(unsigned k=0;k<2;k++){
        char prefix[176];edge_prefix(e,prefix,k);
        uv_put(o,k,base+k,prefix,verified[k],step);
    }
    return 1;
}
static void learn_edges(PrismOrganism *o,IngestWorkerTask *tasks,unsigned n){
    Live *l=o->live;UState *s=&l->s;
    if(l->flags&NO_GRAPH)return;
    unsigned births=0;
    for(unsigned i=0;i<n;i++){
        IngestWorkerTask *task=tasks+i;
        s->raw_edges+=task->edge_count;
        for(int j=0;j<4096;j++){
            unsigned delta=task->word_freq[j];
            if(UINT32_MAX-s->term_freq[j]>=delta)s->term_freq[j]+=delta;
            s->term_total+=delta;
        }
        if(!(l->flags&NO_USAGE)){
            s->stream_tokens+=task->tokens_out;s->stream_blocks+=task->blocks;
            for(int a=0;a<4;a++)for(int k=0;k<9;k++){
                int64_t *r=&s->view[a].r[k];
                int64_t mean=task->projected[a][k]/(int64_t)(task->blocks+1);
                *r=(*r-*r/64)+mean*l->seed->gain[k][a%3];
            }
        }
        for(unsigned j=0;j<task->nf;j++){
            UEdge *v=task->facts+j;
            unsigned h=0;
            for(;h<s->nedge;h++)if(s->edge[h].evidence==v->evidence)break;
            if(h==s->nedge){
                if(h==MAX_FACT)continue;
                v->kind=frame_admit(o,v);if(v->kind>=GRAM_CAP)continue;
                s->edge[h]=*v;uv_address(o,v,l->address+h);
                uv_bind_cue(o,l->address[h].subject,&s->subject[h]);
                if(!s->relation[v->kind].scale)
                    uv_bind_cue(o,l->address[h].relation,&s->relation[v->kind]);
                s->nedge++;s->links++;
            }
            UEdge *e=s->edge+h;
            e->hits++;
            if(!(l->flags&NO_USAGE))e->usage=uv_learn(e->usage,1024*(int)(affinity(o,e->dst)+affinity(o,e->src)),e->hits);
            if(!e->organ && births<2 && s->accepted<180){
                int rc=grow_pair(o,e);if(rc<=0)e->organ=UINT32_MAX;
                births++;
            }
        }
        /* Causal learning from a bounded sample on every nonempty worker.
           Tokenization and 112/LEGO statistics use the full burst path. */
        if(task->n_train>1){
            uv_observe_trace(o,task->train,task->n_train>12?12:task->n_train);
        }
    }
}
#include "council.inc"
#include "compose.inc"
static int live_graph_answer(PrismOrganism *o,const char *in,char *out,unsigned cap,PrismConverseReport *r){
    Live *l=o->live; UState *s=&l->s;
    l->code=0;
    if(l->flags&NO_GRAPH)return 0;
    if(!s->nedge)return 0;
    /* Verify before answering. Each candidate is generated from its own organ
       and compared with the stored edge text; the first chain that reproduces
       both endpoints is the answer. A ranking mistake therefore costs time,
       not correctness. */
    int cand[16];
    unsigned nc=0;
    /* The structural reader runs first: it compares an edge's subject address
       against every same-length token window of the question. A turn with no
       matching subject is not a graph question, and answering it from an
       unrelated chain is the failure mode this gate removes. */
    nc = subject_match_list(o, in, cand, 12u);
    if(!nc)return 0;
    int tl[8];
    unsigned nt=thematic_list(o,in,tl,8u);
    for(unsigned k=0;k<nt&&nc<16u;k++){
        int dup=0;
        for(unsigned j=0;j<nc;j++)if(cand[j]==tl[k])dup=1;
        if(!dup)cand[nc++]=tl[k];
    }
    /* First pass: verified two-hop chains only (zero 1-hop dialogue/silent hijack). */
    for(unsigned ci=0;ci<nc;ci++){
        int best=cand[ci];
        l->npass=0;l->last_source=-1;
        UEdge *e=s->edge+best;
        if(!e->organ && !allocate_pair(o))continue;
        if(!e->organ && grow_pair(o,e)<=0){e->organ=UINT32_MAX;continue;}
        if(graph_chain(o,e,in,out,cap,r))return 1;
    }
    return 0;
}
int prism_rc_trace(PrismOrganism *o,const char *in,char *out,size_t cap){
    if(!o||!in||!out||cap<256)return -1;
    pthread_mutex_lock(&o->mu);
    Live *l=o->live; UState *s=&l->s;
    unsigned saved=l->flags;
    l->flags&=~(unsigned)NO_GRAPH;
    int sm=subject_match(o,in);
    int tl[8]; unsigned nt=thematic_list(o,in,tl,8u);
    int second=-1;
    if(sm>=0)second=graph_next(o,s->edge+sm,in);
    size_t pos=0;
    pos+=(size_t)snprintf(out+pos,cap-pos,"{\"nedge\":%u,\"sm\":%d,\"second\":%d,\"tl\":[",s->nedge,sm,second);
    for(unsigned k=0;k<nt&&pos+16<cap;k++)pos+=(size_t)snprintf(out+pos,cap-pos,"%s%d",k?",":"",tl[k]);
    if(sm>=0&&pos+320<cap){
        const UEdge *e=s->edge+sm;
        pos+=(size_t)snprintf(out+pos,cap-pos,"],\"first\":{\"src\":\"%.60s\",\"pred\":\"%.30s\",\"dst\":\"%.60s\",\"aux\":%u,\"tid\":%u,\"organ\":%u}}",e->src,e->predicate,e->dst,e->aux,e->target_id,e->organ);
    }else snprintf(out+pos,cap-pos,"]}");
    if(pos+360<cap){
        const RcField *f=&l->rc;
        pos+=(size_t)snprintf(out+pos,cap-pos,
          ",\"seam\":{\"nw\":%u,\"passes\":%u,\"gated\":%u,\"shift\":%u,\"comm_q12\":%lld,"
          "\"roundtrip_l1\":%lld,\"kerr_l1\":%lld,\"lens_ok\":%u,\"lens_err\":%u,"
          "\"accepted\":%u,\"scan_atoms\":%u,\"write_l1\":%lld,\"scan_energy\":%lld}",
          f->nW,f->passes,f->gated,f->shift,(long long)f->comm_q12,
          (long long)f->roundtrip_l1,(long long)f->kerr_l1,f->lens_ok,f->lens_err,
          f->accepted,f->scan_atoms,(long long)f->write_l1,(long long)f->scan_energy);
    }
    if(pos+32<cap&&sm<0){
        QueryKey q;uv_text(o,in,&q);
        size_t keep=pos;
        pos+=(size_t)snprintf(out+pos,cap-pos,",\"probe\":[");
        unsigned shown=0;
        for(unsigned i=0;i<s->nedge&&shown<8u&&pos+200<cap;i++){
            Anchor k=l->address[i].subject;
            Cue pr={{0,0,0,0}};
            int ov=uv_span(&q,k,&pr);
            if(ov<=0)continue;
            int32_t ps=uv_match(o,pr,k.key,s->edge[i].usage,l->s.subject+i,NULL);
            pos+=(size_t)snprintf(out+pos,cap-pos,"%s{\"i\":%u,\"ov\":%d,\"pos\":%d,\"w\":%u,\"qn\":%u}",shown?",":"",i,ov,ps,(unsigned)k.words,q.n);
            shown++;
        }
        snprintf(out+pos,cap-pos,"]}");
        (void)keep;
    }
    l->flags=saved;
    pthread_mutex_unlock(&o->mu);
    return 0;
}

int prism_live_json(PrismOrganism *o,int idx,char *out,size_t cap){
    if(!o||!out||!cap)return -1;
    pthread_mutex_lock(&o->mu);
    Live *l=o->live;UState *s=&l->s;
    int n=-1;
    unsigned seen[4]={0};
    for(int a=0;a<4;a++)seen[a]=__builtin_popcount(l->address_hits[a]);
    if(idx<0){
        n=snprintf(out,cap,"{\"ym_nodes\":%u,\"code_edges\":%u,\"indexed_terms\":%u,\"stream_edges\":%llu,\"joins\":%u,\"predicates\":%u,\"births\":%llu,\"rejected\":%llu,\"observations\":%llu,\"mrail\":%llu,\"steps\":%llu,\"changes\":%llu,\"shifts\":%llu,\"cuts\":[%u,%u,%u,%u],\"selectors\":[%u,%u,%u,%u],\"calls\":[%llu,%llu,%llu,%llu],\"signed_writes\":%llu,\"chains\":%llu,\"stream_tokens\":%llu,\"stream_blocks\":%llu,\"rail_continued\":%llu,\"active_addresses\":[%u,%u,%u,%u],\"return_crc\":%u,\"usage_crc\":%u,\"map112_crc\":%u,\"lego\":%u,\"f30\":%u,\"return_reads\":%llu,\"return_hits\":%llu,\"cue_hits\":%llu,\"repeat_errors\":%llu}",
            o->ym_n_nodes,l->loaded,l->nwords,(unsigned long long)s->raw_edges,s->nedge,s->ngram,(unsigned long long)s->accepted,(unsigned long long)s->refused,(unsigned long long)s->samples,(unsigned long long)o->brain->mrail_seq,(unsigned long long)l->steps,(unsigned long long)l->changed,(unsigned long long)l->shifts,l->cut[0],l->cut[1],l->cut[2],l->cut[3],
            l->last_sel[0],l->last_sel[1],l->last_sel[2],l->last_sel[3],(unsigned long long)l->signal[0],(unsigned long long)l->signal[1],(unsigned long long)l->signal[2],(unsigned long long)l->signal[3],
            (unsigned long long)s->lift_commits,(unsigned long long)s->joins_used,(unsigned long long)s->stream_tokens,(unsigned long long)s->stream_blocks,(unsigned long long)s->revived,seen[0],seen[1],seen[2],seen[3],pc_crc32_ieee((uint8_t*)s->binding,sizeof s->binding),pc_crc32_ieee((uint8_t*)s->view,sizeof s->view),pc_crc32_ieee((uint8_t*)&o->brain->map112,sizeof o->brain->map112),o->brain->n_lego_bricks,o->brain->n_f30_skeletons,(unsigned long long)l->reads,(unsigned long long)l->hits,(unsigned long long)l->cue_hits,(unsigned long long)o->brain->repeat_errors);
    }else if((uint32_t)idx<s->nedge){
        UEdge *e=&s->edge[idx];
        n=snprintf(out,cap,"{\"source\":\"%s\",\"predicate\":\"%s\",\"target\":\"%s\",\"root\":%u,\"code\":%u,\"word\":\"%s\",\"from\":\"%s\",\"action\":\"%s\",\"to\":\"%s\",\"organ\":%u,\"hits\":%u}",e->src,e->predicate,e->dst,e->root,e->code,e->term,e->codefrom,e->action,e->codeto,e->organ,e->hits);
    }
    pthread_mutex_unlock(&o->mu);return n<0||(size_t)n>=cap?-1:0;
}
