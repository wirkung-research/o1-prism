/* Whole-word containment with a one-byte tolerance per word.
   A subject witness has to reappear in the question as a run of complete
   words. A fragment of the subject (two words of three, or any common
   substring) is not a subject witness, and that fragment is exactly what made
   a short learned edge answer an unrelated question. The one-byte tolerance
   is the same distance the address signature tolerates, so a paraphrase with
   a dropped letter still reads. No word list participates: the test is the
   word boundary plus a Hamming bound, both structural. */
static int wc_sep(int c){
    return c==' '||c=='\t'||c=='\n'||c=='\r'||c=='"'||c=='\''||c=='`'||
           c=='('||c==')'||c=='['||c==']'||c=='{'||c=='}'||c=='<'||c=='>'||
           c==','||c==';'||c==':'||c=='!'||c=='?'||c=='.';
}
static unsigned wc_split(const char *s,const char *bg[],unsigned bl[],unsigned cap){
    unsigned n=0;const char *p=s;
    while(*p&&n<cap){
        while(*p&&wc_sep((unsigned char)*p))p++;
        if(!*p)break;
        const char *b=p;
        while(*p&&!wc_sep((unsigned char)*p))p++;
        const char *e=p;
        while(e>b&&wc_sep((unsigned char)e[-1]))e--;
        if(e>b){bg[n]=b;bl[n]=(unsigned)(e-b);n++;}
    }
    return n;
}
/* Two words agree within a typed one-edit bound. Equal-length words tolerate
   one substituted letter only from length 3 up: a substitution on a two-letter
   word would equate half the alphabet ("is"~"in"), so short equal-length words
   compare exactly. Unequal-length words tolerate one inserted/deleted letter
   at any length, which is exactly the deletion-variant shape ("bt"->"but",
   "i"->"if"). The edit type, not a run-level string distance, carries the
   discrimination: a dropped letter reads, a renamed predicate does not. */
static int wc_word_eq(const char *a,unsigned la,const char *b,unsigned lb){
    if(!1)return la==lb&&!memcmp(a,b,la);
    if(la==lb){
        if(la<3u)return !memcmp(a,b,la);
        unsigned bad=0;
        for(unsigned i=0;i<la;i++)if(a[i]!=b[i]&&++bad>1u)return 0;
        return 1;
    }
    const char *s=a,*l=b;unsigned ls=la,ll=lb;
    if(la>lb){s=b;l=a;ls=lb;ll=la;}
    if(ll!=ls+1u)return 0;
    unsigned i=0,j=0,skips=0;
    while(i<ls){
        if(s[i]==l[j]){i++;j++;continue;}
        if(++skips>1u)return 0;
        j++;
        if(j>ll)return 0;
    }
    return 1;
}
static int wc_lev1(const char *a,unsigned la,const char *b,unsigned lb){
    if(la>lb){const char *t=a;a=b;b=t;unsigned u=la;la=lb;lb=u;}
    if(lb-la>1u)return 0;
    if(la==lb){
        unsigned bad=0;
        for(unsigned i=0;i<la;i++)if(a[i]!=b[i]&&++bad>1u)return 0;
        return 1;
    }
    unsigned i=0,j=0,skips=0;
    while(i<la){
        if(a[i]==b[j]){i++;j++;continue;}
        if(++skips>1u)return 0;
        j++;
    }
    return 1;
}
/* The subject has to reappear as a run of complete words. The witness window
   is the first SPAN bytes of the normalized subject, cut back to the last
   complete word so a truncated byte cannot invent a word. The edit bound is
   per word and typed (see wc_word_eq): a deletion variant reads, a renamed
   predicate does not. No run-level string distance participates. */
static int word_contain(const char *hay,const char *needle){
    char wc_hay[4096],nn_buf[160];
    rc_normalize(hay,wc_hay,sizeof wc_hay);
    rc_normalize(needle,nn_buf,sizeof nn_buf);
    size_t nn_len=strlen(nn_buf);
    if(nn_len>(unsigned)SPAN){
        nn_len=(unsigned)SPAN;
        while(nn_len&&!wc_sep((unsigned char)nn_buf[nn_len]))nn_len--;
        nn_buf[nn_len]=0;
    }
    hay=wc_hay;needle=nn_buf;
    const char *nb[16];unsigned nl[16];
    unsigned nn=wc_split(needle,nb,nl,16u);
    if(!nn)return 0;
    const char *hb[MAX_WORDS];unsigned hl[MAX_WORDS];
    unsigned hn=wc_split(hay,hb,hl,(unsigned)MAX_WORDS);
    if(!hn||nn>hn)return 0;
    for(unsigned s=0;s+nn<=hn;s++){
        unsigned k=0;
        for(;k<nn;k++)if(!wc_word_eq(nb[k],nl[k],hb[s+k],hl[s+k]))break;
        if(k==nn)return 1;
    }
    return 0;
}
/* All continuations of a vertex compete. A predicate is a measured
   relation key, never a fixed bonus for a literal substring. */
static int relation_score(PrismOrganism *o,const QueryKey *q,unsigned i){
    Live *l=o->live;
    const UEdge *e=l->s.edge+i;
    const Anchor k=l->address[i].relation;
    Cue probe={0};
    int overlap=uv_span(q,k,&probe);
    if(overlap<=128)return 0;
    int strength=uv_match(o,probe,k.key,e->usage,l->s.relation+e->kind,NULL);
    return strength>3050*16?strength:0;
}
static unsigned graph_next_list(PrismOrganism *o,const UEdge *first,const char *in,int *out,unsigned cap){
    Live *l=o->live;
    QueryKey q;uv_text(o,in,&q);
    PrismHoecCarrier h;
    int32_t best_sc[8];int best_id[8];uint8_t best_named[8];
    unsigned nb=0;
    for(unsigned k=0;k<cap&&k<8u;k++){best_sc[k]=INT32_MIN;best_id[k]=-1;best_named[k]=0;}
    for(unsigned i=0;i<l->s.nedge;i++){
        UEdge *e=l->s.edge+i;
        if(e==first || e->aux!=first->target_id || e->organ==UINT32_MAX ||
           strcasecmp(first->dst,e->src) || !strcasecmp(first->src,e->dst))continue;
        if(!nb)start_readers(o,in,&h);
        int reader=0;
        int32_t vote=edge_vote(o,&h,e->dst,e->usage,&reader);
        Cue object={0};
        Anchor k=l->address[i].object;
        int32_t span=uv_span(&q,k,&object);
        int32_t signs[4]={relation_score(o,&q,i),span>128?uv_match(o,object,k.key,e->usage,NULL,NULL):0,
                          vote,affinity(o,e->dst)*1024};
        int v=uv_collect(l,signs,e->usage);
        /* A question may name the relation it wants continued. That name is an
           operator on the continuation set: a candidate whose predicate is
           present as complete words in the question ranks before one whose
           predicate is not. */
        uint8_t named=(uint8_t)(1&&word_contain(in,e->predicate));
        if(nb>=1u&&v<=best_sc[nb-1u]&&nb>=cap)continue;
        unsigned pos=nb<cap?nb:cap-1u;
        while(pos>0&&v>best_sc[pos-1]){
            best_sc[pos]=best_sc[pos-1];best_id[pos]=best_id[pos-1];best_named[pos]=best_named[pos-1];--pos;
        }
        best_sc[pos]=v;best_id[pos]=(int)i;best_named[pos]=named;
        if(nb<cap)nb++;
    }
    unsigned named_n=0;
    for(unsigned k=0;k<nb;k++)if(best_named[k])named_n++;
    if(named_n){
        unsigned w=0;
        for(unsigned k=0;k<nb;k++)if(best_named[k])out[w++]=best_id[k];
        if(nb)l->code=0;
        return named_n;
    }
    for(unsigned k=0;k<nb;k++)out[k]=best_id[k];
    if(nb)l->code=0;
    return nb;
}
static unsigned subject_match_list(PrismOrganism *o,const char *in,int *out,unsigned cap){
    Live *l=o->live;
    QueryKey q;uv_text(o,in,&q);
    int best_id[16]; int64_t best_key[16]; int best_side[16]; int best_pos[16];
    unsigned nb=0;
    if(cap>16u)cap=16u;
    for(unsigned k=0;k<cap;k++){best_id[k]=-1;best_key[k]=INT64_MIN;best_side[k]=0;best_pos[k]=0;}
    for(unsigned i=0;i<l->s.nedge;i++){
        const UEdge *e=l->s.edge+i;
        Anchor k=l->address[i].subject;
        if(e->organ==UINT32_MAX)continue;
        /* Word-padded anchor " X " has nid==3 for 1-char subjects like "B":
           require at least 4 padded bytes (>= 2 content bytes) to prevent
           1-character single-letter hijacks on open dialogue. */
        if(k.nid < 4u)continue;
        Cue probe={0};int side=0;
        int overlap=uv_span(&q,k,&probe);
        if(overlap<=128)continue;
        int32_t pos=uv_match(o,probe,k.key,e->usage,l->s.subject+i,&side);
        if(pos<3050*16)continue;
        if(1&&!word_contain(in,e->src))continue;
        int typed=relation_score(o,&q,i),next=0;
        for(unsigned j=0;j<l->s.nedge;j++){
            const UEdge *z=l->s.edge+j;
            if(z->aux!=e->target_id || z->target_id==e->aux || z->organ==UINT32_MAX)continue;
            int c=relation_score(o,&q,j);
            if(c>next)next=c;
        }
        /* Require a genuine relation witness (direct or downstream 2-hop). */
        if(!typed && !next)continue;
        /* If only a short direct predicate (like "is") matched with no 2-hop
           downstream witness and a short subject, reject spurious hijacks. */
        if(!next && k.nid < 8u)continue;
        int32_t ev[4]={pos,overlap*256,typed>next?typed:next,0};
        int rank=uv_collect(l,ev,e->usage);
        unsigned extent=(overlap==256)?k.words:0;
        int has_next = next > 0 ? 1 : 0;
        /* Composite deterministic priority: 2-hop witness > exact extent > rank */
        int64_t key = ((int64_t)has_next << 52) | ((int64_t)(extent & 255u) << 44)
                    | ((int64_t)(overlap & 511u) << 34) | (int64_t)(uint32_t)(rank + 0x40000000);
        if(nb>=cap && key<=best_key[cap-1u])continue;
        unsigned p0 = nb<cap ? nb : cap-1u;
        while(p0>0 && key>best_key[p0-1u]){
            best_key[p0]=best_key[p0-1u]; best_id[p0]=best_id[p0-1u];
            best_side[p0]=best_side[p0-1u]; best_pos[p0]=best_pos[p0-1u];
            --p0;
        }
        best_key[p0]=key; best_id[p0]=(int)i; best_side[p0]=side; best_pos[p0]=pos;
        if(nb<cap)nb++;
    }
    for(unsigned k=0;k<nb;k++)out[k]=best_id[k];
    if(nb){ l->code=best_side[0]; l->source_score=best_pos[0]; }
    return nb;
}
static int subject_match(PrismOrganism *o,const char *in){
    int c[1];
    return subject_match_list(o,in,c,1u) ? c[0] : -1;
}
static int graph_next(PrismOrganism *o,const UEdge *first,const char *in){
    int c[1];
    if(!graph_next_list(o,first,in,c,1u))return -1;
    return c[0];
}

static int graph_chain(PrismOrganism *o,UEdge *first,const char *in,char *out,unsigned cap,PrismConverseReport *r){
    Live *l=o->live;
    int second_c[4];
    unsigned ns=graph_next_list(o,first,in,second_c,4u);
    for(unsigned si=0;si<ns;si++){
    int second=second_c[si];
    if(second<0)continue;
    UEdge *end=l->s.edge+second;
    if(!end->organ&&grow_pair(o,end)<=0){end->organ=UINT32_MAX;return 0;}
    char a[512],b[512],c[512];PrismQVecGenReport gen;
    if(read_edge(o,first,0,a,&gen)||read_edge(o,end,0,b,&gen)||read_edge(o,end,1,c,&gen))return 0;
    /* Two different syndrome classes form an executable union. */
    QVecOrgan *left=&o->organs[first->organ],*right=&o->organs[end->organ+1];
    if(!left->syndrome_mask||!right->syndrome_mask||(left->syndrome_mask&right->syndrome_mask))return 0;
    uint64_t edge_ids[2]={first->evidence,end->evidence};
    uint64_t sig=pc_fnv1a64(edge_ids,sizeof edge_ids);
    int dest=-1;
    char name[32];snprintf(name,sizeof name,"CHAIN_%016llx",(unsigned long long)sig);
    for(int j=64;j<96;j++){
        if(o->organs[j].active&&!strcmp(o->organs[j].name,name)){dest=j;break;}
        if(!o->organs[j].active && dest<0)dest=j;
    }
    if(dest<0)return 0;
    if(!o->organs[dest].active){
        PrismChimeraReport cr;
        if(pc_chimera_unlocked(o,first->organ,end->organ+1,dest,name,&cr)||cr.syn_and||!cr.ok)return 0;
    }
    uint64_t m[PRISM_ORGAN_WORDS]={0};pc_bit_set(m,dest);
    char prompt[176],actual[512],clean[512];
    unsigned saved=o->live->flags;
    o->live->flags|=NO_ORGAN_READ;
    edge_prefix(first,prompt,0);
    if(pc_generate_internal(o,m,1,prompt,0,64,240,actual,sizeof actual,NULL,&gen)){o->live->flags=saved;return 0;}
    pc_trim_str(actual,clean,sizeof clean);
    if(strcmp(a,clean)){o->live->flags=saved;return 0;}
    edge_prefix(end,prompt,1);
    if(pc_generate_internal(o,m,1,prompt,0,64,240,actual,sizeof actual,NULL,&gen)){o->live->flags=saved;return 0;}
    o->live->flags=saved;
    pc_trim_str(actual,clean,sizeof clean);
    if(strcmp(c,clean))return 0;
    snprintf(out,cap,"%s. [root#%u]\n%s. [root#%u]\n%s: %s. [PRSM#%u]",a,first->root,b,end->root,end->term,c,end->code);
    r->route_id=8;r->top_organ_id=dest;r->decode_tok_per_sec=gen.decode_tok_per_sec;
    l->s.joins_used++;l->last_source=second;
    pc_mrail_commit_unlocked(o->brain,4,0x52,first->organ,end->organ,sig);
    edge_prefix(first,prompt,0);
    uv_put(o,2,dest,prompt,out,sig);
    return 1;
    }
    return 0;
}
