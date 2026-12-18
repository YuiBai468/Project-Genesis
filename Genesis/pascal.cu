// Genesis. Model dimensions fixed by SHAPES. All flattened indices fit signed int.
typedef long long I;
__device__ float maximum(float a) {
    for(int k=16;k;k>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,k));
    return a;
}
__device__ int q(float x,float scale) {
    return max(-127,min(127,__float2int_rn(x/scale))) & 255;
}
extern "C" __global__ void weights(const float *g,const I *ids,int *w,float *s,float *b,
                                   int n,int rows,int cols,int start,int offset) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(i>=n*rows)return;
    int id=ids[i/rows],r=i%rows;
    const float *x=g+id*96243+start+r*(cols+1);
    float mx=0;
    for(int k=l;k<cols;k+=32) mx=fmaxf(mx,fabsf(x[k]));
    float scale=fmaxf(maximum(mx)/127.f,1.e-20f);
    if(!l){ s[id*232+offset+r]=scale;b[id*232+offset+r]=x[cols]; }
    int base=id*22496+(start-392-offset)/4+r*(cols/4);
    for(int k=l;k<cols/4;k+=32){
        unsigned int z=0;
        for(int j=0;j<4;j++)z|=(unsigned)q(x[k*4+j],scale)<<(8*j);
        w[base+k]=z;
    }
}
extern "C" __global__ void pack(const float *x,int *a,float *s,int cols){
    int i=blockIdx.x,l=threadIdx.x;
    x+=i*cols;
    float mx=0;
    for(int j=l;j<cols;j+=128)mx=fmaxf(mx,fabsf(x[j]));
    __shared__ float tmp[4];
    mx=maximum(mx);
    if(l%32==0)tmp[l/32]=mx;
    __syncthreads();
    float sc=fmaxf(fmaxf(fmaxf(tmp[0],tmp[1]),fmaxf(tmp[2],tmp[3]))/127.f,1.e-20f);
    if(l==0)s[i]=sc;
    for(int k=l;k<cols/4;k+=128){
        unsigned int z=0;
        for(int j=0;j<4;j++)z|=(unsigned)q(x[k*4+j],sc)<<(8*j);
        a[i*(cols/4)+k]=z;
    }
}
extern "C" __global__ void dot(const int *w,const float *s,const float *b,const int *a,
                               const float *sx,float *y,int rows,int width,int offset,int base){
    int i=blockIdx.x,r=blockIdx.y*8+threadIdx.x/32,l=threadIdx.x%32;
    int acc=0;
    for(int j=l;j<width;j+=32){
        int p=w[i*22496+base+r*width+j],v=a[i*width+j];
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(acc) : "r"(p),"r"(v),"r"(acc));
    }
    for(int k=16;k;k>>=1)acc+=__shfl_down_sync(0xffffffff,acc,k);
    int t=i*232+offset+r;
    if(!l)y[i*rows+r]=acc*sx[i]*s[t]+b[t];
}
extern "C" __global__ void rays(const float *rgb,const I *pos,const I *look,const float *eye,
    const I *ray,const bool *wall,const I *occ,const I *pix,const I *morph,const float *mask,float *out,int side,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x,i=id/32,col=id%32;
    if(i>=n)return;
    const I *sample=pix+morph[i]*32;
    int x=pos[i]%side,y=pos[i]/side,u=sample[col];
    bool blocked=false;
    float distance=23+9*eye[2*i+1];
    float color[3];
    for(int r=0;r<32;r++){
        int j=(look[i]*1024+r*32+u)*2;
        int p=((y+(int)ray[j+1]+side)%side)*side+((x+(int)ray[j]+side)%side);
        if(sample[r]==r){
            float mul=!blocked && r+1<=distance ? (1-(r+1)*.022f)*mask[morph[i]*3360] : 0;
            for(int k=0;k<3;k++)color[k]=rgb[p*3+k]*mul;
        }
        for(int k=0;k<3;k++)out[i*3360+((31-r)*32+col)*3+k]=color[k];
        blocked|=wall[p]||occ[p]>=0;
    }
}
extern "C" __global__ void fields(const float *src,const float *sound,const float *chem,
    const I *adj,const float *gain,const bool *wall,float *audio,float *odor,int m){
    int idx=blockIdx.x*blockDim.x+threadIdx.x,i=idx/64,c=idx%64;
    if(i>=m)return;
    float v=0,h=0;
    for(int k=0;k<4;k++){
        int j=adj[i*4+k];
        v+=sound[j*64+c]*.205f+src[j*80+c]*gain[i*4+k];
        if(c<16)h+=chem[j*16+c];
    }
    audio[idx]=wall[i]?0:v+.15f*src[i*80+c];
    if(c<16)odor[i*16+c]=wall[i]?0:.65f*chem[i*16+c]+.29f*(h*.25f)+src[i*80+c+64];
}
extern "C" __global__ void update(float *head,float *trace,const float *f,const float *prev,
    const float *td,const float *term,const float *eps,float lr,float inv,int deciding,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x,i=j/5635,c=j%5635;
    if(i>=n)return;
    float v=head[j],feat=f[i*49+c%49];
    if(c<5586){
        int k=i*5586+c;
        float t=trace[k];
        v+=lr*t*td[i];
        if(deciding){t=.91f*t+inv*eps[i*114+c/49]*feat;trace[k]=t;}
        v+=lr*t*term[i];
    }else{
        v+=3*lr*prev[i*49+c%49]*td[i];
        v+=3*lr*feat*term[i];
    }
    head[j]=fminf(2.f,fmaxf(-2.f,v));
}
