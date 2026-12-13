/* 40 bounded modes. Preserve one-character entity names and all interior words. */
static int key_normal(const char *src,char dst[128],int intent) {
    (void)intent;
    char input[1024];size_t n=0;
    for(const unsigned char *p=(const unsigned char*)src;*p;p++){
        unsigned ch=*p;
        if(n+2>=sizeof input)return 0;
        if(isalnum(ch)||ch>=128||ch=='-'||ch=='_'||ch=='.'||ch=='/') input[n++]=ch<128?tolower(ch):ch;
        else if(n&&input[n-1]!=' ')input[n++]=' ';
    }
    while(n&&(input[n-1]==' '||input[n-1]=='.'))n--;
    input[n]=0;
    char *start=input;
    if(!*start||strlen(start)>=128)return 0;
    memcpy(dst,start,strlen(start)+1);
    return 1;
}
static int key_slot(PrismBrainImage *b,const char *s,int intent,char key[128]){
    if(!key_normal(s,key,intent))return -2;
    int match=-1;
    for(unsigned i=0;i<PRISM_HOLO_USER_MODES;i++){
        PrismHoloKeyMeta *k=&b->holo_keys[i];
        if(!(k->active||k->tombstoned)||strcmp(key,k->topic_terms))continue;
        if(match>=0)return -2;
        match=i;
    }
    return match;
}
