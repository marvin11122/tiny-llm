#include <stdio.h>
#include <math.h>
#include <string.h>
extern void gemm_micro_sse42_4x8(const float*A,const float*B,float*C,unsigned long K,unsigned long lda_bytes,unsigned long ldc_bytes);
// ABI: A 4 rows (lda bytes), B packed Kx8 contiguous rows (32B each), C 4x8 ldc; computes C += A*B (alpha=1,beta=1)
static void ref(const float*A,const float*B,float*C,int K,int lda,int ldn){
 for(int i=0;i<4;i++)for(int j=0;j<8;j++){float s=0;for(int k=0;k<K;k++)s+=A[i*lda+k]*B[k*8+j];C[i*ldn+j]+=s;}}
static int run(int K,int lda,int ldn){
 float A[4*16],B[16*8],C1[4*8],C2[4*8];
 for(int i=0;i<4*16;i++)A[i]=0.01f*(i%11-5);
 for(int i=0;i<16*8;i++)B[i]=0.02f*(i%7-3);
 for(int i=0;i<32;i++)C1[i]=C2[i]=0.25f*(i%3);
 ref(A,B,C2,K,lda,ldn==8?8:8);
 // ref above uses B packed stride 8; C row stride in ref call unused for B, C indexed ldn=8 packed here
 gemm_micro_sse42_4x8(A,B,C1,K,(unsigned long)lda*4,(unsigned long)8*4);
 float md=0; for(int i=0;i<32;i++){float d=fabsf(C1[i]-C2[i]); if(d>md)md=d;}
 printf("K=%d lda=%d maxdiff=%g %s\n",K,lda,md, md<1e-3?"OK":"FAIL");
 return md>=1e-3;
}
int main(){int f=0; f+=run(1,1,8); f+=run(3,4,8); f+=run(16,16,8); return f?1:0;}
