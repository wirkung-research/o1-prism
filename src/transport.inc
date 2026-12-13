/* Four signed internal frames. Every path sees the same carrier before selection.
   The 9-term accumulator tracks the symmetric projection. 256-channel filters
   are a separate stream: they retain separate channel coefficients. */
/* One four-bit physical selector. Character scores use the same local
   Pauli projections for an observation, an admission and a read. */
static unsigned uv_frame(const Live *l,int a,const int32_t x[256]){
    if(l->flags&NO_VIEW)return 0;
    int64_t scores[16]={0},energy=0,total=0;
    for(int j=0;j<256;j++)energy+=(int64_t)x[j]*x[j];
    for(int k=0;k<9;k++)total+=llabs(l->s.view[a].r[k]);
    if(!energy)return 0;
    for(int k=0;k<9;k++){
        unsigned w=l->seed->act[k].xz;
        O1Pauli p=l->pulled[a][k];
        int64_t dot=0;
        for(int j=0;j<256;j++){
            int64_t v=(int64_t)x[j]*x[j^(p.xz&255)];
            dot+=(p.sign^__builtin_parity(j&(p.xz>>8)))?-v:v;
        }
        int64_t coeff=dot*l->seed->gain[k][a%3]/energy;
        if(total && !(l->flags&NO_USAGE))
            coeff+=(int64_t)((__int128)l->s.view[a].r[k]*4096/total);
        scores[4*((w>>6)&3)+((w>>14)&3)]=coeff;
    }
    for(int h=1;h<16;h*=2)for(int i=0;i<16;i+=2*h)for(int j=i;j<i+h;j++){
        int64_t v=scores[j],b=scores[j+h];scores[j]=v+b;scores[j+h]=v-b;
    }
    unsigned top=0;
    for(unsigned j=1;j<16;j++)if(scores[j]>scores[top])top=j;
    return top;
}
static unsigned uv_select(Live *l,int a,const int32_t x[256]){
    unsigned frame=uv_frame(l,a,x);
    l->last_sel[a]=frame;
    l->address_hits[a]|=(uint16_t)(1u<<frame);
    return frame;
}
static unsigned uv_tile(unsigned a,const int32_t q[256]){
    /* Address a filter by energy centroid and the strongest mode. */
    uint64_t energy=0,moment=0;
    unsigned peak=0;
    for(unsigned j=0;j<256;j++){
        uint64_t x=(int64_t)q[j]*q[j];
        energy+=x;moment+=x*j;
        if(abs(q[j])>abs(q[peak]))peak=j;
    }
    unsigned layer=energy?(unsigned)(moment*69/(256*energy)):0;
    return (3*layer+a%3)*48+(peak*48/256);
}

typedef struct {int64_t active,continuous;uint32_t n,seen,better,ok;} AzResult;
static int32_t prism_mobius_boost_q16(int32_t a_in, int32_t b_in){
    int64_t a=a_in<-65200?-65200:(a_in>65200?65200:a_in);
    int64_t b=b_in<-65200?-65200:(b_in>65200?65200:b_in);
    int64_t num=a+b;
    int64_t den=65536LL+((a*b)>>16);
    if(den<64)den=64;
    int64_t res=(num*65536LL)/den;
    if(res<-65400)res=-65400;else if(res>65400)res=65400;
    return (int32_t)res;
}
static int prism_antizeno_stream(const int32_t *stream_q16,const int32_t *ricci_q16,
                                 uint32_t n_steps,int32_t theta_q16,uint32_t tau_sk,AzResult *out){
    if(!stream_q16||!ricci_q16||n_steps==0u||!out)return -1;
    if(tau_sk==0u)tau_sk=8u;
    int64_t az=stream_q16[0],z=stream_q16[0];
    uint32_t events=0u;
    for(uint32_t t=1u;t<n_steps;++t){
        int64_t xt=stream_q16[t];
        z=(3LL*z+xt)>>2;
        int64_t rt=(int64_t)ricci_q16[t];
        int64_t abs_rt=rt<0?-rt:rt;
        if(abs_rt>(int64_t)theta_q16||(t%tau_sk)==0u){
            events++;
            az=(15LL*az+xt)>>4;
        }
    }
    out->active=az;out->continuous=z;out->n=events;out->seen=n_steps;
    int64_t abs_az=az<0?-az:az,abs_z=z<0?-z:z;
    out->better=(abs_az>abs_z)?1u:0u;out->ok=out->better;
    return 0;
}
static int32_t prism_mobius_score(const int32_t *pos_ev_q16,const int32_t *ricci_w_q16,
                                  uint32_t n_pos,const int32_t *contra_ev_q16,uint32_t n_contra){
    int32_t acc=0;
    if(pos_ev_q16){
        for(uint32_t i=0u;i<n_pos;++i){
            int64_t ev=pos_ev_q16[i];
            if(ricci_w_q16)ev=(ev*(int64_t)ricci_w_q16[i])>>16;
            acc=prism_mobius_boost_q16(acc,(int32_t)ev);
        }
    }
    if(contra_ev_q16){
        for(uint32_t i=0u;i<n_contra;++i){
            acc=prism_mobius_boost_q16(acc,(int32_t)(0u-(uint32_t)contra_ev_q16[i]));
        }
    }
    return acc;
}
static int64_t uv_learn(int64_t u,int32_t evidence,unsigned count){
    int32_t last=(int32_t)(u/256),d=evidence-last;
    if(count%8 && abs(d)<=4096)return u;
    int32_t samples[2]={last,evidence},drift[2]={0,d};
    AzResult r={0};
    if(prism_antizeno_stream(samples,drift,2,count%8?4096:-1,8,&r))return u;
    return r.active*256;
}
/* Zero remains zero, negative remains negative. Prior changes magnitude
   only if fresh evidence is on the positive side of the light cone. */
static int32_t uv_modulate(int32_t v,int64_t u){
    if(v<=0||!u)return v;
    int64_t gated=u*v/65536;
    return (int32_t)(prism_moebius_add_q24((int64_t)v*256,gated)/256);
}
static int32_t uv_collect(const Live *l,const int32_t ev[4],int64_t prior){
    int32_t weights[4]={16384,16384,16384,16384};
    int32_t q=prism_mobius_score(ev,weights,4,NULL,0);
    return uv_modulate(q,(l->flags&NO_USAGE)?0:prior);
}

static int pc_iq_forecast(PrismOrganism *,const int32_t [256],int);
static void pc_iq_observed(PrismOrganism *,unsigned,int,int);
static void uv_observe(PrismOrganism *o,const int32_t x[256],const int32_t y[256],const int32_t key[256]){
    Live *l=o->live;
    if(l->flags&NO_USAGE)return;
    int on=pc_iq_forecast(o,x,0),fr=pc_iq_forecast(o,x,1);
    int64_t best=INT64_MIN;
    unsigned winner=0;
    for(int order=0;order<4;order++){
        int a=(order+(on<0?0:on))&3;
        unsigned view=l->labels[a][uv_select(l,a,key)];
        int64_t reward=0;
        int64_t u[256],v[256];
        int scale=l->plan[a].width;uv_fast(l->plan+a,x,u);
        uv_fast(l->plan+a,y,v);
        for(int k=0;k<9;k++){
            O1Pauli o=l->seed->act[k];int64_t dot=0;
            for(int j=0;j<256;j++){
                int64_t val=u[j]*v[j^(o.xz&255)];
                dot+=(o.sign^__builtin_parity(j&(o.xz>>8)))?-val:val;
            }
            int64_t *z=&l->s.view[a].r[k];
            /* Bounded fixed-point rapidity, exponential retention. */
            int64_t delta=dot/scale*l->seed->gain[k][a%3];
            reward+=__builtin_parity(o1_swap(view)&o.xz)?-delta:delta;
            *z=(*z-*z/512)+delta;
        }
        if(reward>best||(reward==best&&(unsigned)a<winner)){best=reward;winner=a;}
    }
    pc_iq_observed(o,winner,on,fr);
    l->s.samples++;
}
static void uv_observe_trace(PrismOrganism *o,const uint16_t *ids,int n){
    PrismHoecCarrier st;pc_carrier_reset(&st);
    int32_t fs[256],tp[256],x[2][256],key[256];
    for(int i=0;i<n;i++){
        pc_carrier_step(&st,ids[i],0);pc_carrier_raw_features(&st,fs,tp,NULL);
        pc_norm_centered_q12(fs,o->mu_fs_q16,x[i&1]);
        if(i)uv_observe(o,x[1-(i&1)],x[i&1],key);
        pc_norm_centered_q12(tp,o->mu_top_q16,key);
    }
}
/* A signed Pauli word on 256 lanes transported through the full prefix.
   Pullback includes the sign. P^-1 R P is evaluated by conjugating each
   term, preserving the unedited exterior instead of changing its state. */
static int uv_sign(Live *l,int a,int s,int k) {
    O1Pauli in=l->pulled[a][k];
    unsigned spatial=l->seed->act[k].xz;
    return in.sign ^ __builtin_parity(o1_swap(l->labels[a][s])&spatial);
}
static void uv_mix(Live *l,int a,unsigned s,const int32_t q[256],int64_t out[256]){
    for(int j=0;j<256;j++)out[j]=(int64_t)q[j]*32768;
    for(int k=0;k<9;k++){
        O1Pauli p=l->pulled[a][k];
        p.sign=uv_sign(l,a,s,k);
        o1_add(out,q,p,l->seed->gain[k][a%3]);
    }
}
static void pc_mrail_commit_unlocked(PrismBrainImage *,uint8_t,uint16_t,int64_t,int64_t,uint64_t);
/* x and out are in the same HOEC basis. A maps to the reader. The
   inverse belongs before comparison with the native atom or next state. */
static void uv_response(const Live *l,unsigned a,unsigned code,unsigned tile,
                        const int32_t x[256],int32_t out[256]){
    if(l->flags&NO_DONOR){memcpy(out,x,256*sizeof *x);return;}
    const UwPlan *plan=l->plan+a;
    const int8_t *t=l->filters+1024*tile;
    unsigned shift=code&255,phase=code>>8;
    int64_t y[256],local[256];
    int32_t correction[256];
    uv_fast(plan,x,y);
    for(unsigned j=0;j<256;j++)
        local[j^shift]=__builtin_parity(j&phase)?-y[j]:y[j];
    for(unsigned j=0;j<256;j++){
        unsigned lane=j^shift;
        int64_t r=0;
        for(unsigned k=0;k<4;k++)
            r+=t[256*k+lane]*local[lane^((1u<<k)-1)];
        y[j]=(__builtin_parity(j&phase)?-r:r)/128;
    }
    uv_backward(plan,y,correction);
    for(unsigned j=0;j<256;j++)correction[j]+=x[j];
    pc_norm_centered_q12(correction,NULL,out);
}

/* Per-organ values use the already materialized Walsh rows as distributed
   keys. Every occupied atom can activate its own organ. The positive
   half-overlap boundary is the eight-sigma null for 256 random signs. */
static void uv_recall(const PrismOrganism *o,const int32_t tp[256]){
    Live *l=o->live;
    int64_t w[256]; uint64_t key[4]={0};
    for(int j=0;j<256;j++)w[j]=tp[j];
    pc_fwht256_i64(w);
    for(int j=0;j<256;j++)if(w[j]>=0)key[j>>6]|=1ULL<<(j&63);
    int64_t acc[256]={0};int total=0;
    l->reads++;l->peak_return=0;
    for(unsigned id=0;id<PRISM_MAX_ORGANS;id++){
        const Binding *b=l->s.binding+id;
        if(!b->valid)continue;
        const QVecOrgan *organ=o->organs+id;
        if(!organ->active||organ->phase_sign<=0||b->organ_crc!=organ->body_crc32)continue;
        int best=0;
        for(unsigned t=0;t<organ->n_atoms;t++){
            const uint8_t *u=organ->atoms[t].u_bits_256;
            int dist=0;
            for(int j=0;j<4;j++){
                uint64_t x;memcpy(&x,u+8*j,8);
                dist+=__builtin_popcountll(key[j]^x);
            }
            int overlap=256-2*dist;
            if(overlap>best)best=overlap;
            if(best==256)break;
        }
        if(best<=128)continue;
        /* Per-organ alignment gate. A binding whose displacement opposes the
           live state is stale for this turn and contributes nothing, so one
           organ cannot drag the hand-back away from fresh atom evidence. */
        int64_t align=0, nb2=0, nt2=0;
        for(int j=0;j<256;j++){
            align+=(int64_t)b->value[j]*tp[j];
            nb2+=(int64_t)b->value[j]*b->value[j];
            nt2+=(int64_t)tp[j]*tp[j];
        }
        if(align<=0 || !nb2 || !nt2)continue;
        if((__int128)align*align*4 < (__int128)nb2*nt2*3)continue;
        int weight=best-128;
        weight*=weight;
        total+=weight;
        if(best>l->peak_return)l->peak_return=best;
        for(int j=0;j<256;j++)acc[j]+=(int64_t)b->value[j]*weight;
    }
    if(total)l->hits++;
    int64_t peak=0;
    for(int j=0;j<256;j++){
        l->recalled[j]=(int32_t)(acc[j]/(total>16384?total:16384));
        if(llabs((int64_t)l->recalled[j])>peak)peak=llabs((int64_t)l->recalled[j]);
    }
    /* Same amplitude domain as the carrier features, so the hand-back can be
       added to the atom score without a per-turn rescaling heuristic. */
    if(peak)for(int j=0;j<256;j++)l->recalled[j]=(int32_t)(((int64_t)l->recalled[j]*4096)/peak);
}

static void uv_head(const PrismOrganism *org,const int32_t fs[256],const int32_t tp[256],unsigned domain,int a){
    Live *l=org->live;
    (void)fs;(void)domain;
    unsigned address=uv_select(l,a,tp);
    unsigned label=l->labels[a][address];
    l->head_code[a]=label;
    unsigned tile=uv_tile(a,tp);
    int32_t query[256];
    int64_t projected[256];
    uv_mix(l,a,address,tp,projected);
    for(int j=0;j<256;j++)query[j]=(int32_t)(projected[j]/32768);
    pc_norm_centered_q12(query,NULL,query);
    uv_response(l,a,label,tile,query,l->head[a]);
    /* Same coordinates and units on both terms. The common vector is
       already usage-weighted when committed. No change of basis here. */
    if(!(l->flags&(NO_RETURN|NO_ORGAN_READ))&&l->peak_return){
        for(int j=0;j<256;j++)query[j]=l->head[a][j]+l->recalled[j];
        pc_norm_centered_q12(query,NULL,l->head[a]);
    }
    l->signal[a]++;
}
typedef struct {
    const PrismOrganism *org;
    const int32_t *fs,*tp;
    int a;
} UvWork;
static void *uv_side(void *arg){
    UvWork *w=arg;
    uv_head(w->org,w->fs,w->tp,5,w->a);
    return NULL;
}
static void uv_heads(const PrismOrganism *org,const int32_t fs[256],const int32_t tp[256],unsigned domain){
    /* The organ hand-back is read once per prefill by the caller; repeating
       it here would make the head depend on how often a token was decoded. */
    /* Fan out only at a graph decision. Short token steps keep the same
       four views in the calling thread to avoid per-token pthread overhead. */
    if(domain!=5){for(int a=0;a<4;a++)uv_head(org,fs,tp,domain,a);return;}
    pthread_t tid[4]; UvWork w[4];int ok[4]={0};
    for(int a=1;a<4;a++){
        w[a]=(UvWork){org,fs,tp,a};
        ok[a]=pthread_create(&tid[a],NULL,uv_side,w+a)==0;
        if(!ok[a])uv_side(w+a);
    }
    uv_head(org,fs,tp,domain,0);
    for(int a=1;a<4;a++)if(ok[a])pthread_join(tid[a],NULL);
}
/* Integer M-Rail reduction. A signed evidence component is
   half the change in cosine to the atom's +/-1 Walsh key (norm 16).
   In Q16 the two normalizers cancel: 65536 = 4096 * 16. */
static void uv_vote(const PrismOrganism *org,int32_t *ids,int32_t *arms,int64_t *sc,
                    const int32_t fs[256],const int32_t tp[256],const int64_t uw[256]){
    Live *l=org->live;
    if((l->flags&(NO_FIELD|NO_STEP))||ids[0]<0)return;
    if(ids[1]<0)return;
    const CauswtV8Atom *t[2]={&org->organs[arms[0]].atoms[ids[0]],&org->organs[arms[1]].atoms[ids[1]]};
    if(t[0]->tok_ids[0]==t[1]->tok_ids[0]&&(t[0]->torus_class==t[1]->torus_class||
       (t[0]->torus_class<10&&t[1]->torus_class<10)))return;
    uv_heads(org,fs,tp,t[0]->domain_id);
    int32_t ev[2][4];
    for(int a=0;a<4;a++){
        int64_t hw[256],corr[2]={0};
        for(int j=0;j<256;j++)hw[j]=l->head[a][j];
        pc_fwht256_i64(hw);
        for(int j=0;j<256;j++){
            int64_t delta=(hw[j]>>4)-uw[j];
            for(int k=0;k<2;k++)
                corr[k]+=(t[k]->u_bits_256[j>>3]>>(j&7)&1)?delta:-delta;
        }
        for(int k=0;k<2;k++)ev[k][a]=(int32_t)(corr[k]/2);
    }
    int64_t nsc[2];
    for(int k=0;k<2;k++){
        int32_t q16=prism_mobius_score(ev[k],NULL,4,NULL,0);
        int64_t prior=(l->flags&NO_USAGE)?0:org->brain->organ_moebius_u_q24[arms[k]];
        int64_t odds=prism_moebius_odds_q24((int64_t)uv_modulate(q16,prior)*256);
        nsc[k]=(int64_t)(((__int128)sc[k]*odds)/256);
        if(nsc[k]<=0)nsc[k]=1;
    }
    int agree_flip = 0;
    for(int a=0;a<4;a++) if(ev[1][a] > ev[0][a]) agree_flip++;
    if(nsc[1] > nsc[0] + (nsc[0] >> 1) && agree_flip == 4){
        sc[0]=nsc[1]; sc[1]=nsc[0];
        int32_t n=ids[1];ids[1]=ids[0];ids[0]=n;
        n=arms[1];arms[1]=arms[0];arms[0]=n;
        l->changed++;l->s.live_changes++;
    }
}

/* State-only hand-back. The organ records the seam response of the prefix
   state; the observed text never enters the binding. The recalled
   displacement is therefore a state fingerprint of the organ, not a stored
   reply, and cannot replay a previous answer. */
static void uv_put_state(PrismOrganism *o,unsigned a,uint32_t oid,const char *prefix,uint64_t reason){
    Live *l=o->live;
    if(l->flags&(NO_FIELD|NO_RETURN|NO_ORGAN_READ))return;
    const QVecOrgan *organ=&o->organs[oid];
    if(!organ->active||organ->phase_sign<=0||!organ->n_atoms)return;
    uint16_t ids[1024];
    int n=pc_vocab_encode(o,(const uint8_t*)prefix,strlen(prefix),ids,1024);
    if(n<=0)return;
    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    for(int i=0;i<n;i++)pc_carrier_step(&st,ids[i],0);
    int32_t fs[256],tp[256],q[256],target[256];
    pc_carrier_raw_features(&st,fs,tp,NULL);
    pc_norm_centered_q12(tp,o->mu_top_q16,q);
    unsigned sel=(l->flags&IDENTITY_WRITE)?0:uv_select(l,a,q);
    unsigned code=l->labels[a][sel];
    unsigned tile=uv_tile(a,q);
    Binding *b=&l->s.binding[oid];
    uv_response(l,a,code,tile,q,target);
    int64_t evidence=0;
    for(int j=0;j<256;j++)evidence+=(int64_t)target[j]*q[j];
    if(b->visits<65535)b->visits++;
    if(!(l->flags&NO_USAGE)){
        int64_t *u=o->brain->organ_moebius_u_q24+oid;
        *u=uv_learn(*u,(int32_t)(evidence/256),b->visits);
    }
    for(unsigned j=0;j<256;j++)b->value[j]=(int16_t)target[j];
    b->organ_crc=organ->body_crc32;
    b->valid=1;
    l->s.lift_commits++;
    l->s.winner[a]=oid;
    l->s.digest[a]=reason;
    pc_mrail_commit_unlocked(o->brain,4,0x79u,l->cut[a],((uint64_t)code<<16)|oid,reason);
}

/* Bind a verified transition to the whole organ.
   A^-1 S^-1 F S A acts on the observed HOEC difference. In the bound
   Walsh coordinates the scalar update requires no further conjugation. */
static void uv_put(PrismOrganism *o,unsigned a,uint32_t oid,const char *prefix,
                   const char *observed,uint64_t reason){
    Live *l=o->live;
    if(l->flags&NO_FIELD)return;
    const QVecOrgan *organ=&o->organs[oid];
    if(!organ->active||organ->phase_sign<=0||!organ->n_atoms)return;

    PrismHoecCarrier st;
    pc_carrier_reset(&st);
    uint16_t ids[1024];
    int n=pc_vocab_encode(o,(const uint8_t*)prefix,strlen(prefix),ids,1024);
    if(n<=0)return;
    for(int i=0;i<n;i++)pc_carrier_step(&st,ids[i],0);
    int32_t x[256],prev[256],tp[256],q[256],target[256];
    pc_carrier_raw_features(&st,x,prev,NULL);
    char text[1024];
    int len=snprintf(text,sizeof text," %s\n",observed);
    if(len<=0 || (size_t)len>=sizeof text)return;
    n=pc_vocab_encode(o,(const uint8_t*)text,(unsigned)len,ids,1024);
    if(n<=0)return;
    for(int i=0;i<n;i++)pc_carrier_step(&st,ids[i],0);
    pc_carrier_raw_features(&st,x,tp,NULL);
    for(unsigned j=0;j<256;j++)tp[j]-=prev[j];
    pc_norm_centered_q12(tp,NULL,q);
    int32_t prefix_key[256];
    pc_norm_centered_q12(prev,o->mu_top_q16,prefix_key);
    unsigned sel=(l->flags&IDENTITY_WRITE)?0:uv_select(l,a,prefix_key);
    unsigned code=l->labels[a][sel];
    unsigned tile=uv_tile(a,prefix_key);
    Binding *b=&l->s.binding[oid];
    uv_response(l,a,code,tile,q,target);
    int64_t evidence=0;
    for(int j=0;j<256;j++)evidence+=(int64_t)target[j]*q[j];
    if(b->visits<65535)b->visits++;
    if(!(l->flags&NO_USAGE)){
        int64_t *u=o->brain->organ_moebius_u_q24+oid;
        *u=uv_learn(*u,(int32_t)(evidence/256),b->visits);
    }
    if(!(l->flags&NO_RETURN)){
        for(unsigned j=0;j<256;j++)b->value[j]=(int16_t)target[j];
        b->organ_crc=organ->body_crc32;
        b->valid=1;
        l->s.lift_commits++;
    }
    l->s.winner[a]=oid;
    l->s.digest[a]=reason;
    pc_entangle_on_raw(o->brain,896+a,oid);
    pc_mrail_commit_unlocked(o->brain,4,0x71u,l->cut[a],((uint64_t)code<<16)|oid,reason);
    uv_observe_trace(o,ids,n>16?16:n);
}
