#pragma once
#include "o1_field.h"
typedef struct {
    unsigned char proj[24],atoms[1902][160];
    int32_t delta[2][4][256], prior[2][40];
    O1Pauli act[9];
    int16_t gain[9][3];
} Seed;
int unified_seed(const char *file,Seed *out);
