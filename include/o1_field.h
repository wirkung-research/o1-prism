/* o1 PRISM | David Tom Foss, 2026 | See LICENSE
   Eight-wire boundary compiler. Real Clifford phase convention (-1)^s X^x Z^z.
   All physical Z edits are relative to the same rank-completed graph.
   A relative action is projective (overall signs are not stored). */
#ifndef O1_FIELD_H
#define O1_FIELD_H
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
enum { O1_PAGES=125, O1_BANDS=15625, O1_SITES=1000000 };
typedef struct { uint16_t image[16], signs; } O1Frame;
typedef struct { O1Frame after[O1_PAGES], total; uint32_t interior, boundary, edges, bands_fixed; } O1Field;
typedef struct { uint64_t row[64], dz[64], linear; } O1Patch;
typedef struct { uint16_t xz; int sign; } O1Pauli;
_Static_assert(sizeof(O1Frame)==34,"Clifford frame");
static inline uint64_t o1_bit(unsigned i){return UINT64_C(1)<<i;}
static inline unsigned o1_low(uint64_t a){return __builtin_ctzll(a);}
static inline void o1_edge(O1Patch *a,int i,int j){
    if(i==j)return;
    a->row[i]|=o1_bit(j); a->row[j]|=o1_bit(i);
}
static void o1_graph(O1Patch *p, unsigned band){
    memset(p,0,sizeof *p);
    uint64_t seed=(uint64_t)band*UINT64_C(0x9E3779B97F4A7C15)^UINT64_C(0xBF58476D1CE4E5B9);
    for(unsigned i=0;i<64;i++){
        p->dz[i]=o1_bit(i);
        if(i<63)o1_edge(p,i,i+1);
        if(i<56)o1_edge(p,i,i+8);
        o1_edge(p,i,((seed>>(i&31))+i*7u)&63u);
    }
}
/* Sum both bits of a pivot. The exponent ab+aA+bB becomes AB. A common
   factor of two and an input-independent phase drop out. dz propagates
   all 64 derivatives of the surviving linear terms in the same pass. */
static void o1_eliminate(O1Patch *p, unsigned a,unsigned b){
    uint64_t mask=~(o1_bit(a)|o1_bit(b));
    uint64_t u=p->row[a]&mask,v=p->row[b]&mask;
    uint64_t lin=p->linear;
    p->linear^=(u&v)^((lin>>a&1)?v:0)^((lin>>b&1)?u:0);
    for(uint64_t m=u|v;m;m&=m-1){
        unsigned i=o1_low(m);
        if(u>>i&1){p->row[i]^=v;p->dz[i]^=p->dz[b];}
        if(v>>i&1){p->row[i]^=u;p->dz[i]^=p->dz[a];}
        p->row[i]&=mask;
    }
    p->row[a]=p->row[b]=0;
}
static inline uint16_t o1_swap(uint16_t w){return (w>>8)|(w<<8);}
static inline int o1_parity(uint16_t w){return __builtin_parity(w&(w>>8)&255);}
static inline uint16_t o1_xor_map(const O1Frame *f,uint16_t w){
    uint16_t r=0;
    for(;w;w&=w-1)r^=f->image[o1_low(w)];
    return r;
}
static O1Pauli o1_map(const O1Frame *f,uint16_t w){
    O1Pauli a={0,__builtin_parity(f->signs&w)};
    for(;w;w&=w-1){
        uint16_t v=f->image[o1_low(w)];
        a.sign^=__builtin_parity((a.xz>>8)&v);
        a.xz^=v;
    }
    return a;
}
static O1Frame o1_identity(void){
    O1Frame f={0};
    for(int i=0;i<16;i++)f.image[i]=1u<<i;
    return f;
}
static O1Frame o1_product(const O1Frame *left,const O1Frame *right){
    O1Frame f={0}; f.signs=right->signs;
    for(int i=0;i<16;i++){
        O1Pauli a=o1_map(left,right->image[i]);
        f.image[i]=a.xz;f.signs^=(uint16_t)(a.sign<<i);
    }
    return f;
}
static void o1_diagonal(const O1Patch *p,unsigned offset,uint16_t *w,int *sign){
    uint8_t x=*w&255;
    for(unsigned m=x;m;m&=m-1){
        unsigned i=o1_low(m);
        uint8_t row=p->row[offset+i]>>offset;
        *sign^=__builtin_parity(row&(m-1)&m)^(int)(p->linear>>(offset+i)&1);
        *w^=(uint16_t)(row<<8);
    }
}
/* Complete the cross matrix at its rank deficit. On each failed pivot
   the remaining Schur column is zero. Toggling a still-unused original
   row at that column adds one rank without modifying earlier pivots. */
static O1Patch original;
static O1Frame o1_band(unsigned band,uint16_t columns[64],O1Field *stats){
    O1Patch p;o1_graph(&p,band);original=p;
    if(stats){
        unsigned twice=0;
        for(int i=0;i<64;i++) twice+=__builtin_popcountll(p.row[i]);
        stats->edges+=twice/2+(band+1<O1_BANDS?8:0);
    }
    unsigned added=0;
    uint64_t middle=UINT64_C(0x00ffffffffffff00);
    while(middle){
        unsigned i=o1_low(middle);
        uint64_t choices=middle&p.row[i];
        if(!choices){
            /* Pair isolated directions only after exhausting the existing pivots. */
            for(uint64_t r=middle;r;r&=r-1){
                i=o1_low(r);choices=p.row[i]&middle;
                if(choices)break;
            }
        }
        middle^=o1_bit(i);
        unsigned j=o1_low(choices?choices:middle);
        if(!choices){o1_edge(&p,i,j);original.row[i]^=o1_bit(j);original.row[j]^=o1_bit(i);added++;}
        middle^=o1_bit(j);
        o1_eliminate(&p,i,j);
    }
    if(stats)stats->interior+=added;
    uint8_t c[8],left[8],right[8],orig[8];
    for(int i=0;i<8;i++){
        c[i]=left[i]=p.row[i]>>56;
        orig[i]=i;right[i]=1u<<i;
    }
    unsigned fixed=0,unused=255;
    uint8_t pivots[8],inverse[8];
    for(int i=0;i<8;i++){
        int r=i;
        while(r<8 && !(left[r]&unused))r++;
        if(r==8){
            r=i;unsigned bit=unused&-unused;
            left[i]^=bit;c[orig[i]]^=bit;original.row[orig[i]]^=o1_bit(56+o1_low(bit));original.row[56+o1_low(bit)]^=o1_bit(orig[i]);fixed++;
        }
        unsigned j=o1_low(left[r]&unused);unused^=1u<<j;
        pivots[i]=j;
        uint8_t t=left[r];left[r]=left[i];left[i]=t;
        t=right[r];right[r]=right[i];right[i]=t;
        t=orig[r];orig[r]=orig[i];orig[i]=t;
        for(int k=0;k<8;k++)if(k!=i && (left[k]>>j&1)){
            left[k]^=left[i];right[k]^=right[i];
        }
    }
    for(int i=0;i<8;i++)inverse[pivots[i]]=right[i];
    if(stats){stats->boundary+=fixed;stats->bands_fixed+=(fixed+added!=0);}
    O1Frame f={0};
    /* D_R P_(C^-1) H D_L, then the actual eight-edge seam unless at the exit. */
    for(int i=0;i<16;i++){
        uint16_t w=1u<<i;int sign=0;
        o1_diagonal(&p,0,&w,&sign);
        sign^=o1_parity(w);w=o1_swap(w);
        uint16_t h=0;
        for(int j=0;j<8;j++){
            h|=__builtin_parity(inverse[j]&w)<<j;
            if((w>>(8+j))&1)h^=(uint16_t)c[j]<<8;
        }
        o1_diagonal(&p,56,&h,&sign);
        if(band+1<O1_BANDS){sign^=o1_parity(h);h=o1_swap(h);}
        f.image[i]=h; f.signs|=(uint16_t)(sign<<i);
    }
    if(columns){
        memset(columns,0,64*sizeof *columns);
        for(int j=0;j<8;j++){
            for(uint64_t m=p.dz[j];m;m&=m-1)columns[o1_low(m)]^=f.image[8+j];
            for(uint64_t m=p.dz[56+j];m;m&=m-1)columns[o1_low(m)]^=1u<<(j+(band+1<O1_BANDS?0:8));
        }
    }
    return f;
}
static void o1_field_init(O1Field *out,uint16_t *profile){
    memset(out,0,sizeof *out); O1Frame suffix=o1_identity();
    for(int b=O1_BANDS-1;b>=0;b--){
        if(b%125==124)out->after[b/125]=suffix;
        uint16_t v[64];
        O1Frame f=o1_band(b,profile?v:NULL,out);
        if(profile)for(int j=0;j<64;j++)profile[b*64+j]=o1_xor_map(&suffix,v[j]);
        suffix=o1_product(&suffix,&f);
    }
    out->total=suffix;
}
static int o1_site(const O1Field *field,uint32_t site,uint16_t *delta){
    if(!field||!delta||site>=O1_SITES)return -1;
    unsigned b=site/64;
    O1Frame suffix=field->after[b/125];
    for(unsigned i=(b/125+1)*125-1;i>b;i--){
        O1Frame f=o1_band(i,NULL,NULL);
        suffix=o1_product(&suffix,&f);
    }
    uint16_t v[64];o1_band(b,v,NULL);
    *delta=o1_xor_map(&suffix,v[site%64]);return 0;
}
/* Pull an output displacement back to input coordinates via the symplectic inverse. */
static inline O1Pauli o1_pull(const O1Frame *f,uint16_t code){
    uint16_t w=0;
    for(int i=0;i<16;i++)
        w|=__builtin_parity(o1_swap(code)&f->image[i])<<(i^8);
    O1Pauli a=o1_map(f,w);a.xz=w;return a;
}
/* Canonical representative of X^x Z^z, including its noncommutative sign. */
static inline O1Pauli o1_mul(O1Pauli a,O1Pauli b){
    return (O1Pauli){a.xz^b.xz,a.sign^b.sign^__builtin_parity((a.xz>>8)&b.xz)};
}
static inline void o1_add(int64_t dst[256],const int32_t src[256],O1Pauli p,int32_t gain){
    for(int j=0;j<256;j++){
        int64_t v=(int64_t)src[j]*gain;
        dst[j^(p.xz&255)]+=(p.sign^__builtin_parity(j&(p.xz>>8)))?-v:v;
    }
}
/* Materialize U|v> under a canonical global sign. Output divided by sqrt(return value)
   is the normalized boundary transform. The input need not be a stabilizer state. */
static inline int o1_forward(const O1Frame *f,const int32_t src[256],int64_t dst[256]){
    int8_t col[256]={0};
    int anchor=0;
    for(int s=1;s<256;s++){
        O1Pauli a=o1_map(f,s<<8);
        if(a.xz&255)continue;
        if(a.sign!=__builtin_parity(anchor&(a.xz>>8))){
            anchor++;
            if(anchor==256)return -1;
            s=0;
        }
    }
    col[anchor]=1;
    for(int k=8;k<16;k++){
        uint16_t v=f->image[k];
        for(int j=0;j<256;j++)if(col[j]){
            int b=j^(v&255);
            int sign=((f->signs>>k)&1)^__builtin_parity(j&(v>>8));
            col[b]=sign?-col[j]:col[j];
        }
    }
    int scale=0;
    for(int i=0;i<256;i++){scale+=col[i]!=0;dst[i]=0;}
    for(int j=0;j<256;j++)if(src[j]){
        O1Pauli a=o1_map(f,j);
        for(int k=0;k<256;k++)if(col[k]){
            int64_t v=(int64_t)src[j]*col[k];
            dst[k^(a.xz&255)]+=(a.sign^__builtin_parity(k&(a.xz>>8)))?-v:v;
        }
    }
    return scale;
}
/* Optional inverse dictionary. Population happens once per graph, outside
   the 4300-byte streaming index. No site is privileged in the image. */
typedef struct {
    uint32_t first[65536];
    uint16_t origin;
} O1Atlas;
static inline int o1_catalog(O1Atlas *a, O1Field *field) {
    if (!a || !field) return -1;
    uint16_t *d = malloc(sizeof(uint16_t) * O1_SITES);
    if (!d) return -1;
    o1_field_init(field, d);
    for (unsigned i = 0; i < 65536; i++) a->first[i] = UINT32_MAX;
    unsigned n = 0;
    for (unsigned i = 0; i < O1_SITES; i++)
        if (a->first[d[i]] == UINT32_MAX) {
            a->first[d[i]] = i;
            n++;
        }
    a->origin = d[0];
    free(d);
    return (int)n;
}
static inline int o1_locate(const O1Atlas *a, uint16_t code, uint32_t sites[2]) {
    if (!a || !sites) return -1;
    if (!code) return 0;
    if (a->first[code] != UINT32_MAX) {
        sites[0] = a->first[code];
        return 1;
    }
    if (a->first[code ^ a->origin] == UINT32_MAX) return -1;
    sites[0] = 0;
    sites[1] = a->first[code ^ a->origin];
    return 2;
}
/* Integer coefficients for an arbitrary row-major 256 x 256 operator in
   endpoint coordinates. Synthesis has denominator 256. */
static inline void o1_analyze(const int32_t matrix[65536], int64_t weights[65536]) {
    for (int x = 0; x < 256; x++) {
        int64_t t[256];
        for (int j = 0; j < 256; j++) t[j] = matrix[(j ^ x) * 256 + j];
        for (int h = 1; h < 256; h *= 2)
            for (int i = 0; i < 256; i += h * 2)
                for (int j = i; j < i + h; j++) {
                    int64_t a = t[j], b = t[j + h];
                    t[j] = a + b;
                    t[j + h] = a - b;
                }
        for (int z = 0; z < 256; z++) weights[x + 256 * z] = t[z];
    }
}
#endif
