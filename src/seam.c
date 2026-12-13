/* Compile exact signed lifts once, using the rank-completed native band generator. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include "o1_field.h"
typedef uint64_t bits;
enum { N = O1_BANDS };
static unsigned bit(uint64_t x) { return __builtin_ctzll(x); }
static int par(uint64_t x) { return __builtin_parityll(x); }
static const bits inner = UINT64_C(0x00ffffffffffff00);
static bits mv(const O1Patch *a, bits v) {
    bits x = 0;
    for (; v; v &= v - 1)
        x ^= a->row[bit(v)];
    return x;
}
static int q(const O1Patch *a, bits v) {
    int z = 0;
    for (; v; v &= v - 1)
        z ^= par(a->row[bit(v)] & (v & (v - 1)));
    return z;
}
static unsigned ends(bits x) { return (x & 255) | ((x >> 48) & 0xff00); }
static bits spread(unsigned x) { return (x & 255) | ((bits)(x >> 8) << 56); }
typedef struct {
    unsigned short key[16];
    bits right[16], null[48], pair[2];
    int rank;
} Solve;
static unsigned reduce(const Solve *s, unsigned r, bits *x) {
    for (int j = 0; j < 16; j++)
        if (r >> j & 1) {
            r ^= s->key[j];
            *x ^= s->right[j];
        }
    return r;
}
static void build(const O1Patch *a, Solve *s) {
    memset(s, 0, sizeof *s);
    int h = 0;
    for (int i = 8; i < 56; i++) {
        bits v = o1_bit(i);
        unsigned r = reduce(s, ends(a->row[i]), &v);
        if (!r)
            s->null[h++] = v;
        else {
            int j = bit(r);
            s->key[j] = r;
            s->right[j] = v;
            s->rank++;
        }
    }
    for (int i = 0; i < h; i++) {
        bits v = mv(a, s->null[i]);
        for (int j = i + 1; j < h; j++)
            if (par(v & s->null[j])) {
                s->pair[0] = s->null[i];
                s->pair[1] = s->null[j];
                return;
            }
    }
    assert(0);
}
/* left phase is Z^b X^a, right is X^c Z^d after the seam Hadamard. */
static unsigned syndrome(const O1Patch *g, const Solve *s, unsigned prev, unsigned next, bits *t) {
    *t = spread((prev & 255) | (next & 0xff00));
    unsigned rhs = (prev >> 8) | ((next & 255) << 8);
    return reduce(s, rhs ^ ends(mv(g, *t)), t);
}
static bits compile(const O1Patch *a, const Solve *s, unsigned prev, unsigned next, bits *mask) {
    bits t;
    unsigned check = syndrome(a, s, prev, next, &t);
    assert(!check);
    for (int k = 0; k < 4; k++) {
        bits u = t ^ (k & 1 ? s->pair[0] : 0) ^ (k & 2 ? s->pair[1] : 0);
        if (q(a, u) == o1_parity(prev)) {
            bits d = mv(a, u);
            assert(ends(d) == ((prev >> 8) | ((next & 255) << 8)));
            *mask = d & inner;
            return u;
        }
    }
    abort();
}

static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
int unified_seams(O1Frame *frames, uint32_t *cuts,uint16_t labels[4][16],uint64_t overlay[4][2][64]){
    O1Frame total=o1_identity();
    int idx=0;
    pthread_mutex_lock(&lock);
    for(unsigned b=0;b<O1_BANDS;b++){
        uint16_t ca[64]; O1Frame f=o1_band(b,ca,NULL);
        total=o1_product(&f,&total);
        if(idx==4||b<((unsigned[]){311,4096,7996,14000})[idx])continue;
        O1Patch l=original;
        Solve sl,sr;build(&l,&sl);if(sl.rank!=16)continue;
        uint16_t cb[64];O1Frame g=o1_band(b+1,cb,NULL);
        O1Patch r=original;build(&r,&sr);if(sr.rank!=16)continue;
        frames[idx]=total;cuts[idx]=b;
        O1Patch raw;
        for(unsigned side=0;side<2;side++){
            o1_graph(&raw,b+side);
            for(unsigned j=0;j<64;j++)overlay[idx][side][j]=raw.row[j]^(side?r.row[j]:l.row[j]);
        }
        for(int s=0;s<16;s++){
            uint16_t wanted=(uint16_t)(((s&3)<<6)|(((s>>2)&3)<<14));
            bits a,c;
            compile(&l,&sl,0,wanted,&a);compile(&r,&sr,wanted,0,&c);
            uint16_t actual=0,end=0;
            for(bits x=a;x;x&=x-1)actual^=ca[bit(x)];
            end=o1_xor_map(&g,actual);
            for(bits x=c;x;x&=x-1)end^=cb[bit(x)];
            if(end||actual!=wanted){pthread_mutex_unlock(&lock);return -1;}
            for(int j=0;j<s;j++)if(labels[idx][j]==actual){pthread_mutex_unlock(&lock);return -2;}
            labels[idx][s]=actual;
        }
        idx++;
    }
    pthread_mutex_unlock(&lock);
    return idx==4?0:-1;
}
