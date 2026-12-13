#include "butterfly.inc"
/* Not part of the old PRSMBRN1 image. The sidecar is replaced on a successful flush. */
static int live_save(Live *l){
    if(!l || !l->data_ok)return -1;
    char tmp[680];snprintf(tmp,sizeof tmp,"%s.%ld.tmp",l->path,(long)getpid());
    FILE *f=fopen(tmp,"wb"); if(!f)return -1;
    uint8_t hash[32]; pc_sha256((const uint8_t*)&l->s,sizeof l->s,hash);
    int ok=fwrite("PRSMUNI9",8,1,f)==1 && fwrite(hash,32,1,f)==1 &&
        fwrite(&l->s,sizeof l->s,1,f)==1 && !fflush(f) && !fsync(fileno(f));
    if(fclose(f)||!ok||rename(tmp,l->path)){unlink(tmp);return -1;}
    return 0;
}
static void live_close(Live *l){
    if(!l)return;
    free(l->seed);free(l->filters);free(l->first);free(l->next);free(l);
}
static int live_boot(PrismOrganism *org){
    Live *l=org->live=calloc(1,sizeof *l);
    if(!l)return -1;
    l->last_source=-1;
    l->seed=calloc(1,sizeof(Seed));
    l->filters=malloc(TILES*1024u);
    if(!l->seed||!l->filters)return -1;
    const char *root=getenv("PRISM_UNIFIED_HOME");
    if(!root)root=PRISM_HOME;
    char path[640];
    snprintf(path,sizeof path,"%s/o1.prism",org->brain_dir);
    if(access(path,R_OK)!=0) snprintf(path,sizeof path,"%s/brain/o1.prism",root);
    if(access(path,R_OK)!=0) snprintf(path,sizeof path,"%s/o1.prism",root);
    if(unified_seed(path,l->seed))return -1;
    snprintf(path,sizeof path,"%s/donor/contrast.q8",root);
    FILE *fp=fopen(path,"rb");
    int ok=0;
    uint8_t hash[32];
    if(fp){
        ok=fread(l->filters,1024u,TILES,fp)==TILES && fgetc(fp)==EOF;
        fclose(fp);if(!ok)return -1;
        char hex[65];pc_sha256((uint8_t*)l->filters,TILES*1024,hash);pc_hex_encode(hash,32,hex);
        if(strcmp(hex,"a2f1179e2f529cd3b6c38874a9952f5f6544937a800cb7149329e85578941fd8"))return -1;
    }else if(errno==ENOENT){
        memset(l->filters,0,TILES*1024u);
        l->flags|=NO_DONOR;
    }else return -1;
    if(unified_seams(l->frame,l->cut,l->labels,l->overlay))return -1;
    for(int a=0;a<4;a++)for(int k=0;k<9;k++){l->pulled[a][k]=o1_pull(l->frame+a,l->seed->act[k].xz);l->pulled[a][k].sign^=l->seed->act[k].sign;}
    for(int i=0;i<4;i++)if(uv_plan(l->frame+i,l->plan+i))return -1;
    snprintf(l->path,sizeof l->path,"%s/learned.bin",org->brain_dir);
    fp=fopen(l->path,"rb");
    if(fp){
        unsigned char h[40];
        ok=fread(h,40,1,fp)==1&&!memcmp(h,"PRSMUNI9",8)&&fread(&l->s,sizeof l->s,1,fp)==1 && fgetc(fp)==EOF;
        fclose(fp);
        pc_sha256((const uint8_t*)&l->s,sizeof l->s,hash);
        if(!ok||memcmp(h+8,hash,32)||l->s.nedge>MAX_FACT||l->s.ngram>GRAM_CAP)return -1;
    }else if(errno!=ENOENT)return -1;
    l->data_ok=1;
    return 0;
}
static int live_regenerate(PrismOrganism *o){
    Seed *s=o->live->seed;
    static const char *names[]={"ORGAN_EN","ORGAN_DE","ORGAN_MATH","ORGAN_TOOL_CLASSIC","ORGAN_TOOL_SYNTH","ORGAN_PROSE"};
    memcpy(o->proj_idx,s->proj,24);
    CauswtV8Atom *buf=calloc(1902,sizeof *buf);
    if(!buf)return -1;
    for(unsigned i=0;i<6;i++){
        unsigned cnt=0;
        for(unsigned j=0;j<1902;j++){
            unsigned dom=s->atoms[j][0];
            unsigned id=dom<2?dom:dom==3?((j>=116 && j<157)?2:5):((j>=400 && j<532)||(j>=1610&&j<1873)?4:3);
            if(id==i)memcpy(&buf[cnt++],s->atoms[j],160);
        }
        if(o->organs[i].active){
            if(o->organs[i].n_atoms!=cnt||memcmp(o->organs[i].atoms,buf,cnt*160)){free(buf);return -1;}
        }else if(pc_organ_attach_atoms(o,i,names[i],buf[0].domain_id,256,1,0,buf,cnt,NULL)||pc_organ_save_qvec(o,i)){
            free(buf);return -1;
        }
    }
    free(buf);
    memset(s->atoms,0,sizeof s->atoms);
    return 0;
}
