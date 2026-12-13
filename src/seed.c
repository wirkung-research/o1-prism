#define _POSIX_C_SOURCE 200809L
/* The native cold decoder owns key regeneration and shared token rows. */
#define O1_LIBRARY
#include <string.h>
#include "seed.h"
/* Revision 10: no trajectory capture. The seed records only immutable
   model tensors; prompt transcripts are not persisted anywhere. */
#include "o1_decoder.c"
#include <assert.h>
#include "seed.h"
int unified_seed(const char *file, Seed *out){
    Prism *p=o1_open(file);
    if(!p)return -1;
    memcpy(out->proj,p->bank.ghdr.proj_idx,24);
    memcpy(out->delta,p->shift,sizeof out->delta);
    memcpy(out->prior,p->prior,sizeof out->prior);
    memcpy(out->act,p->effects,sizeof out->act);
    memcpy(out->gain,p->gain,sizeof out->gain);
    for(int i=0;i<1902;i++){
        const Ref *r=&p->refs[i];
        unsigned char *a=out->atoms[i];
        memcpy(a,r,12);memcpy(a+12,&p->keys[r->k],84);
        memcpy(a+96,p->tokens[r->t],32);memcpy(a+128,p->logits[r->v],32);
    }
    o1_close(p);return 0;
}
