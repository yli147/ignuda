/* Exercises ignuda's cuBLAS shim: C = alpha*A*B + beta*C, column-major. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef void* cublasHandle_t;
extern int cublasCreate_v2(cublasHandle_t*);
extern int cublasDestroy_v2(cublasHandle_t);
extern int cublasSgemm_v2(cublasHandle_t,int,int,int,int,int,const float*,const float*,int,const float*,int,const float*,float*,int);
extern int cublasDgemm_v2(cublasHandle_t,int,int,int,int,int,const double*,const double*,int,const double*,int,const double*,double*,int);
extern int cudaMalloc(void**,size_t);
extern int cudaMemcpy(void*,const void*,size_t,int);
extern int cudaFree(void*);
extern int cudaDeviceSynchronize(void);

#define CUBLAS_STATUS_NOT_INITIALIZED 1
#define CUBLAS_STATUS_NOT_SUPPORTED 15

int main(){
    const int M=64,N=48,K=32;
    float *A=malloc(sizeof(float)*M*K),*B=malloc(sizeof(float)*K*N),*C=malloc(sizeof(float)*M*N),*ref=malloc(sizeof(float)*M*N);
    for(int i=0;i<M*K;i++)A[i]=(i%7)-3;
    for(int i=0;i<K*N;i++)B[i]=(i%5)-2;
    float alpha=2.0f,beta=0.0f;
    // column-major reference: A is MxK (lda=M), B is KxN (ldb=K), C is MxN (ldc=M)
    for(int c=0;c<N;c++)for(int r=0;r<M;r++){float acc=0;for(int k=0;k<K;k++)acc+=A[(size_t)k*M+r]*B[(size_t)c*K+k];ref[(size_t)c*M+r]=alpha*acc;}
    void *dA,*dB,*dC; cudaMalloc(&dA,sizeof(float)*M*K);cudaMalloc(&dB,sizeof(float)*K*N);cudaMalloc(&dC,sizeof(float)*M*N);
    cudaMemcpy(dA,A,sizeof(float)*M*K,1);cudaMemcpy(dB,B,sizeof(float)*K*N,1);
    cublasHandle_t h; if(cublasCreate_v2(&h)){printf("cublasCreate failed\n");return 1;}
    if(cublasDgemm_v2(NULL,0,0,1,1,1,NULL,NULL,1,NULL,1,NULL,NULL,1)!=CUBLAS_STATUS_NOT_INITIALIZED){
        printf("Dgemm with a null handle must return NOT_INITIALIZED\n");return 1;
    }
    int st=cublasSgemm_v2(h,0,0,M,N,K,&alpha,dA,M,dB,K,&beta,dC,M);
    if(st){printf("sgemm status %d\n",st);return 1;}
    cudaDeviceSynchronize();
    cudaMemcpy(C,dC,sizeof(float)*M*N,2);
    int bad=0; double maxerr=0;
    for(int i=0;i<M*N;i++){double e=fabs(C[i]-ref[i]);if(e>maxerr)maxerr=e;bad+=e>1e-3;}
    printf("sgemm: %s (max abs err %g)\n",bad?"FAIL":"ok",maxerr);

    /* Devices without FP64 should still support cublasCreate and SGEMM. */
    enum { D=2 };
    double Ad[D*D]={1,2,3,4},Bd[D*D]={5,6,7,8},Cd[D*D]={0},Dref[D*D]={0};
    for(int col=0;col<D;col++)for(int row=0;row<D;row++)
        for(int k=0;k<D;k++)Dref[col*D+row]+=Ad[k*D+row]*Bd[col*D+k];
    void *dAd,*dBd,*dCd;
    cudaMalloc(&dAd,sizeof(Ad));cudaMalloc(&dBd,sizeof(Bd));cudaMalloc(&dCd,sizeof(Cd));
    cudaMemcpy(dAd,Ad,sizeof(Ad),1);cudaMemcpy(dBd,Bd,sizeof(Bd),1);
    double dalpha=1.0,dbeta=0.0;
    int dstatus=cublasDgemm_v2(h,0,0,D,D,D,&dalpha,dAd,D,dBd,D,&dbeta,dCd,D);
    if(dstatus==CUBLAS_STATUS_NOT_SUPPORTED){
        printf("dgemm: not supported (device has no FP64)\n");
    }else if(dstatus){
        printf("dgemm status %d\n",dstatus);return 1;
    }else{
        cudaDeviceSynchronize();cudaMemcpy(Cd,dCd,sizeof(Cd),2);
        bad=0;for(int i=0;i<D*D;i++)bad+=Cd[i]!=Dref[i];
        printf("dgemm: %s\n",bad?"FAIL":"ok");
        if(bad)return 1;
    }

    cublasDestroy_v2(h);cudaFree(dA);cudaFree(dB);cudaFree(dC);
    cudaFree(dAd);cudaFree(dBd);cudaFree(dCd);
    return bad!=0;
}
