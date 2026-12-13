/* Signed cosets of a real Clifford column. Quotients with the reference
 * column are characters on the common support. Compile them to butterflies. */
static int uv_plan(const O1Frame *f,UwPlan *p){
    int8_t (*a)[256]=calloc(256,256);
    int32_t x[256]={0};int64_t y[256];if(!a)return -1;
    for(int i=0;i<256;i++){
        x[i]=1;int width=o1_forward(f,x,y);x[i]=0;
        if(width<=0){free(a);return -1;}p->width=width;
        for(int j=0;j<256;j++)a[i][j]=(int8_t)y[j];
    }
    int used[256]={0};int w=p->width;
    for(int k=0;k<256;k+=w){
        int ref=0;while(ref<256&&used[ref])ref++;
        if(ref==256)goto bad;
        unsigned origin=0;while(origin<256&&!a[ref][origin])origin++;
        if(origin>=256)goto bad;
        int n=1;p->rows[k]=origin;
        for(int j=0;j<256 && n<w;j++)if(a[ref][j]){
            int seen=0;for(int z=0;z<n;z++)if(p->rows[k+z]==j)seen=1;
            if(seen)continue;
            for(int z=0;z<n;z++)p->rows[k+n+z]=p->rows[k+z]^j^origin;
            n*=2;
        }
        if(n!=w)goto bad;
        int count=0;int checked[256]={0};
        for(int j=0;j<w;j++)p->out[k+j]=a[ref][p->rows[k+j]];
        for(int i=0;i<256;i++)if(a[i][origin]){
            int sign=a[i][origin]*a[ref][origin], c=0;
            for(int j=1;j<w;j*=2)if(a[i][p->rows[k+j]]!=p->out[k+j]*sign)c|=j;
            for(int j=0;j<w;j++)if(a[i][p->rows[k+j]]!=p->out[k+j]*sign*(__builtin_parity(j&c)?-1:1))goto bad;
            if(checked[c]++||used[i]++)goto bad;
            p->cols[k+c]=i;p->in[k+c]=sign;count++;
        }
        if(count!=w)goto bad;
    }
    free(a);return 0;
bad: free(a);return -1;
}
static void uv_fast(const UwPlan *p,const int32_t x[256],int64_t y[256]){
    int32_t d[256];
    for(int j=0;j<256;j++)d[j]=x[p->cols[j]]*p->in[j];
    for(unsigned h=1;h<p->width;h*=2)for(unsigned i=0;i<256;i+=h*2)for(unsigned j=i;j<i+h;j++){
        int32_t t=d[j],r=d[j+h];d[j]=t+r;d[j+h]=t-r;
    }
    for(int j=0;j<256;j++)y[p->rows[j]]=d[j]*p->out[j];
}
/* U^T/width is the inverse of our unnormalised signed butterfly. */
static void uv_backward(const UwPlan *p,const int64_t y[256],int32_t x[256]){
    int64_t d[256];
    for(int j=0;j<256;j++)d[j]=y[p->rows[j]]*p->out[j];
    for(unsigned h=1;h<p->width;h*=2)for(unsigned i=0;i<256;i+=h*2)for(unsigned j=i;j<i+h;j++){
        int64_t v=d[j],r=d[j+h];d[j]=v+r;d[j+h]=v-r;
    }
    for(int j=0;j<256;j++)x[p->cols[j]]=(int32_t)((d[j]*p->in[j])/(int64_t)p->width);
}
