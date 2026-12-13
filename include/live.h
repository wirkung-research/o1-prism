#pragma once
#include "seed.h"
#include "rcfield.h"
#include <stdbool.h>
#define UV 4
typedef struct {uint8_t rows[256],cols[256];int8_t in[256],out[256];unsigned width;} UwPlan;
#define MAX_FACT 2048
#define GRAM_CAP 64
#define TILES (69u*3u*48u)
#define LEARN_BASE 96u
typedef struct { int64_t r[9]; } UVMemory;
typedef struct { uint64_t bits[4]; } Cue;
enum { MAX_WORDS = 192, SPAN = 48 };
typedef struct {
    int16_t pref_u[MAX_WORDS + 1][256];
    int16_t pref_p[MAX_WORDS + 1][256];
    unsigned n;
    uint16_t nid;
    uint16_t tid[MAX_WORDS];
} QueryKey;
typedef struct { int8_t value[256]; uint16_t scale; } Record;
_Static_assert(sizeof(Record)==258,"wire layout");
typedef struct { Cue key; uint16_t words; uint16_t support; uint16_t nid; uint16_t tid[48]; } Anchor;
typedef struct {
    int16_t value[256];
    uint32_t organ_crc;
    uint16_t valid, visits;
} Binding;
_Static_assert(sizeof(Binding)==520,"organ binding");
typedef struct {
    Cue topic;
    Anchor subject, relation, object;
} EdgeKeys;
typedef struct {
    Anchor prefix;
    Cue words[32];
    uint16_t n,idx[32];
} SeedKeys;
_Static_assert(sizeof(UVMemory)==72,"seam storage");
typedef struct {
    char src[96],dst[96],term[32],predicate[48],codefrom[96],codeto[96],action[24];
    uint32_t root,code,hits,organ,kind,aux,target_id;
    uint64_t evidence;
    int64_t usage;
} UEdge;
typedef struct {char pred[48],pattern[96];int64_t usage;uint32_t count;uint64_t skeleton;} UGrammar;
typedef struct {
    UVMemory view[UV];
    Binding binding[512];
    Record prefix[66],subject[MAX_FACT],relation[GRAM_CAP];
    uint32_t term_freq[4096];
    uint64_t term_total;
    uint32_t rehearsed[66];
    uint64_t stream_tokens,stream_blocks;
    uint64_t digest[4], verified, revived, joins_used, chirality;
    uint64_t blocked[8];
    uint32_t winner[4];
    uint64_t samples,accepted,refused,mutations,native_steps,live_changes,lift_commits,raw_edges,links;
    uint32_t nedge,ngram;
    UGrammar grammar[GRAM_CAP];
    UEdge edge[MAX_FACT];
} UState;
typedef struct {
    UState s;
    EdgeKeys address[MAX_FACT];
    SeedKeys keys[66];
    uint64_t reads,hits,cue_hits;
    int peak_return, source_score;
    unsigned episode;
    uint32_t output_fired;
    UwPlan plan[4];
    O1Pauli pulled[4][9];
    O1Frame frame[UV];
    uint16_t labels[UV][16];
    uint32_t cut[UV];
    uint64_t overlay[UV][2][64];
    int8_t *filters;
    Seed *seed;
    RcField rc;
    int32_t tok_prior[PRISM_VOCAB_SIZE];
    int64_t prior_mean;
    uint32_t prior_ready;
    uint64_t sig_key[32];
    Cue sig_val[32];
    uint32_t sig_n, sig_next;
    unsigned flags;
    int lens,code;uint16_t address_hits[4];unsigned last_sel[4];
    uint32_t witness[4],npass;
    char path[640];
    uint64_t rail_parent;
    uint64_t last_sig;
    int last_source;
    uint64_t changed,steps,chosen[4],signal[4],shifts;
    int last_confidence;
    int data_ok,flushed;
    int32_t head[4][256],recalled[256];
    uint16_t head_code[4];
    uint32_t harvested, stream_at;
    uint32_t *first, *next;
    char words[2048][32], paths[2048][96], dest[2048][96], rel[2048][24];
    unsigned index[4096],coid[2048],nwords,loaded;
} Live;
int unified_seams(O1Frame *,uint32_t *,uint16_t [4][16],uint64_t [4][2][64]);
enum {NO_LENS=1,NO_DONOR=2,NO_USAGE=4,NO_FIELD=8,NO_GRAPH=16,NO_STEP=32,NO_RETURN=64,NO_VIEW=128,NO_RESUME=256,IDENTITY_WRITE=512,NO_ORGAN_READ=1024,NO_CUE_READ=2048,NO_NTT_LENS=4096};
