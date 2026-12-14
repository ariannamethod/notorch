#include "harness/arch.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "qwen35_fixture.h"
#include "qwen35_gqa_fixture.h"
#include "nt_test_tmp.h"
static int checks,failed;
#define CHECK(c,s) do{checks++;if(!(c)){fprintf(stderr,"FAIL: %s\n",s);failed++;}}while(0)
static int inspect(void *user,int layer,int pos,int n,int width,float *x) {
    const float (*golden)[56]=user;CHECK(width==8,"residual width");
    for(int t=0;t<n;t++)for(int j=0;j<width;j++)
        CHECK(fabsf(x[t*width+j]-golden[layer][(pos+t)*width+j])<2e-5f,"independent layer golden");
    return 0;
}
/* The fixture again with every matrix as BF16 (bf16=1), or as F32 holding the same
 * bf16-rounded values (bf16=0): the mapped path and the copied path read one set of numbers. */
static int retype(const char *from,const char *to,int bf16) {
    gguf_file *g=gguf_open(from);gguf_writer *w=g?gguf_write_open(to):NULL;int rc=w?0:-1;
    for(int i=0;!rc && i<g->n_kv_parsed;i++) {
        const gguf_kv *v=&g->kv[i];
        rc=v->type==4?gguf_write_kv_u32(w,v->key,v->val.u32):v->type==6?gguf_write_kv_f32(w,v->key,v->val.f32):
           v->type==8?gguf_write_kv_str(w,v->key,v->val.str):-1;
    }
    for(uint64_t i=0;!rc && i<g->n_tensors;i++) {
        const gguf_tensor_info *t=&g->tensors[i];
        rc=gguf_write_tensor_decl(w,t->name,t->ndim,t->shape,t->ndim==2 && bf16?GGUF_TYPE_BF16:GGUF_TYPE_F32);
    }
    for(uint64_t i=0;!rc && i<g->n_tensors;i++) {
        const gguf_tensor_info *t=&g->tensors[i];
        float *f=gguf_dequant(g,(int)i);uint16_t *h=malloc(t->n_elements*sizeof(uint16_t));
        if(!f || !h)rc=-1;
        for(uint64_t j=0;!rc && t->ndim==2 && j<t->n_elements;j++) {
            uint32_t u;memcpy(&u,f+j,4);u+=0x7fffu+((u>>16)&1u);h[j]=(uint16_t)(u>>16);
            u=(uint32_t)h[j]<<16;memcpy(f+j,&u,4);
        }
        if(!rc)rc=t->ndim==2 && bf16?gguf_write_tensor(w,t->name,h,t->n_elements*2):gguf_write_tensor_f32(w,t->name,f,t->n_elements);
        free(f);free(h);
    }
    if(w){if(rc)gguf_write_abort(w);else rc=gguf_write_close(w);}
    gguf_close(g);return rc;
}
static int stop(void *user,int l,int p,int n,int e,float *x){(void)user;(void)l;(void)p;(void)n;(void)e;(void)x;return 73;}
typedef struct { int selected, arrived, observed; } hook_trial;
static int erase_input(void *user,int layer,int pos,int n,int width,float *x) {
    hook_trial *t=user;
    if(layer==t->selected) {
        CHECK(pos==0 && !t->arrived,"one intervention at the selected mixer");
        t->arrived++;
        memset(x,0,(size_t)n*width*sizeof(float));
    }
    return NT_OK;
}
static int observe_erased(void *user,int layer,int pos,int n,int width,float *x) {
    hook_trial *t=user;
    if(layer==t->selected) {
        CHECK(pos==0 && t->arrived==1,"FFN follows the selected attention hook");
        for(int i=0;i<n*width;i++)CHECK(x[i]==0,"zero input remains zero across the bias-free FFN");
        t->observed++;
    }
    return NT_OK;
}
int main(void) {
    char path[NT_TMP_MAX];nt_test_tmp(path,sizeof path,"notorch-qwen35-XXXXXX");int fd=mkstemp(path);if(fd<0)return 1;close(fd);
    CHECK(!fixture(path,0),"fixture written");gguf_file *g=gguf_open(path);nt_dims d={0};
    void *m=g?nt_arch_qwen35.load(g,&d):NULL;CHECK(m!=NULL,"fixture loads");if(!m){unlink(path);return 1;}
    int ids[]={0,3,5,12,2,6,7};float out[40];
    kv_cache *kv=nt_arch_qwen35.kv_new(m,8);CHECK(kv!=NULL,"family cache");
    for(int chunk=1;chunk<=7;chunk+=2) {
        for(int pos=0;pos<7;pos+=chunk) {
            int n=7-pos<chunk?7-pos:chunk;
            CHECK(!nt_arch_qwen35.forward_residual(m,kv,ids+pos,n,pos,pos+n==7?out:NULL,inspect,(void*)golden_residual),"chunk/decode pass");
        }
        for(int i=0;i<40;i++)CHECK(fabsf(out[i]-golden_logits[i])<2e-5f,"independent final logits");
    }
    for(int layer=0;layer<d.n_layers;layer++) {
        hook_trial t={.selected=layer};
        CHECK(!nt_arch_qwen35.doe->forward(m,kv,ids,7,0,out,erase_input,observe_erased,&t),
              "intervene across full-attention and recurrent blocks");
        CHECK(t.arrived==1 && t.observed==1,"both DOE hooks ran");
    }
    for(int i=0;i<40;i++)out[i]=1234;
    CHECK(nt_arch_qwen35.doe->forward(m,kv,ids,7,0,out,stop,NULL,NULL)==73,"attention hook error propagates");
    CHECK(nt_arch_qwen35.forward(m,kv,ids,1,1,out)==NT_E_STATE,"interrupted recurrent cache needs restart");
    int invalid=40;
    CHECK(nt_arch_qwen35.forward(m,kv,&invalid,1,0,out)==NT_E_TOKEN,"invalid ID");
    CHECK(nt_arch_qwen35.forward(m,kv,ids,7,3,out)==NT_E_CAPACITY,"capacity");
    CHECK(nt_arch_qwen35.forward(m,kv,ids,1,3,out)==NT_E_STATE,"nonconsecutive continuation");
    CHECK(nt_arch_qwen35.forward_residual(m,kv,ids,7,0,out,stop,NULL)==73,"callback failure");
    CHECK(nt_arch_qwen35.forward(m,kv,ids,1,1,out)==NT_E_STATE,"failed cache cannot continue");
    for(int i=0;i<40;i++)CHECK(out[i]==1234,"failure preserves output");
    CHECK(!nt_arch_qwen35.forward(m,kv,ids,7,0,out),"restart from zero resets recurrent state");
    for(int i=0;i<40;i++)CHECK(fabsf(out[i]-golden_logits[i])<2e-5f,"restarted logits");
    kv_cache *wrong=kv_new(4,8,4);
    CHECK(nt_arch_qwen35.forward(m,wrong,ids,1,0,out)==NT_E_CACHE,"ordinary cache refused");kv_free(wrong);
    CHECK(nt_arch_qwen35.kv_new(m,129)==NULL,"model context bound");
    nt_arch_qwen35.kv_free(m,kv);nt_arch_qwen35.free(m);gguf_close(g);
    CHECK(!fixture(path,1),"malformed fixture written");g=gguf_open(path);m=g?nt_arch_qwen35.load(g,&d):NULL;
    CHECK(m==NULL,"missing convolution refused");nt_arch_qwen35.free(m);gguf_close(g);
    printf("Qwen3.5: %d checks, %d failures\n",checks,failed);
    /* Two KV heads, two key heads and two full-attention layers: a head read from
     * the wrong group, or a full layer read at another layer's cache slot, moves
     * these numbers where the fixture above, with one of each, cannot see it. */
    int first=checks,before=failed;
    CHECK(!gqa_fixture(path,0),"GQA fixture written");g=gguf_open(path);
    m=g?nt_arch_qwen35.load(g,&d):NULL;CHECK(m!=NULL,"GQA fixture loads");
    if(m) {
        kv=nt_arch_qwen35.kv_new(m,8);CHECK(kv!=NULL,"GQA family cache");
        for(int chunk=1;kv && chunk<=7;chunk+=2) {
            for(int pos=0;pos<7;pos+=chunk) {
                int n=7-pos<chunk?7-pos:chunk;
                CHECK(!nt_arch_qwen35.forward_residual(m,kv,ids+pos,n,pos,pos+n==7?out:NULL,inspect,(void*)gqa_golden_residual),"GQA chunk/decode pass");
            }
            for(int i=0;i<40;i++)CHECK(fabsf(out[i]-gqa_golden_logits[i])<2e-5f,"GQA independent final logits");
        }
        nt_arch_qwen35.kv_free(m,kv);nt_arch_qwen35.free(m);
    }
    gguf_close(g);
    printf("Qwen3.5 GQA: %d checks, %d failures\n",checks-first,failed-before);
    /* BF16 matrices stay mapped and widen in tiles. On the same bf16-rounded numbers the
     * copied F32 path must agree bit for bit, through prefill chunks and decode. Two builds:
     * with BLAS at the default tile (one tile per fixture matrix, the same sgemm shape), and
     * test_qwen35_tiles without BLAS at 96 bytes, where a matrix spans many ragged tiles.
     * Accelerate rounds a smaller tile shape differently (up to 7.2e-7 here on A18 Pro),
     * so the many-tile case is held exact only where the arithmetic order is ours. */
    first=checks;before=failed;
    char p16[NT_TMP_MAX],p32[NT_TMP_MAX];
    nt_test_tmp(p16,sizeof p16,"notorch-qwen35-bf16-XXXXXX");nt_test_tmp(p32,sizeof p32,"notorch-qwen35-f32-XXXXXX");
    int f16=mkstemp(p16),f32=mkstemp(p32);if(f16>=0)close(f16);if(f32>=0)close(f32);
    CHECK(f16>=0 && f32>=0 && !fixture(path,0) && !retype(path,p16,1) && !retype(path,p32,0),"BF16 and rounded F32 fixtures written");
    gguf_file *g16=gguf_open(p16),*g32=gguf_open(p32);nt_dims d16={0},d32={0};
    void *m16=g16?nt_arch_qwen35.load(g16,&d16):NULL,*m32=g32?nt_arch_qwen35.load(g32,&d32):NULL;
    CHECK(m16 && m32,"BF16 fixture loads");
    float worst=0;
    if(m16 && m32) {
        kv_cache *k16=nt_arch_qwen35.kv_new(m16,8),*k32=nt_arch_qwen35.kv_new(m32,8);
        CHECK(k16 && k32,"BF16 family caches");
        for(int chunk=1;k16 && k32 && chunk<=7;chunk+=2) {
            for(int pos=0;pos<7;pos+=chunk) {
                int n=7-pos<chunk?7-pos:chunk;float o16[40],o32[40];
                CHECK(!nt_arch_qwen35.forward(m16,k16,ids+pos,n,pos,o16) && !nt_arch_qwen35.forward(m32,k32,ids+pos,n,pos,o32),"BF16 chunk/decode pass");
                CHECK(!memcmp(o16,o32,sizeof o16),"mapped BF16 logits equal the copied path bit for bit");
                if(pos+n==7)for(int i=0;i<40;i++)if(fabsf(o16[i]-golden_logits[i])>worst)worst=fabsf(o16[i]-golden_logits[i]);
            }
        }
        nt_arch_qwen35.kv_free(m16,k16);nt_arch_qwen35.kv_free(m32,k32);
    }
    nt_arch_qwen35.free(m16);nt_arch_qwen35.free(m32);gguf_close(g16);gguf_close(g32);unlink(p16);unlink(p32);unlink(path);
    CHECK(worst<1e-2f,"bf16 rounding stays near the F32 golden");
    printf("Qwen3.5 BF16: %d checks, %d failures (max |logit - F32 golden| %.3g)\n",checks-first,failed-before,worst);
    return failed?1:0;
}
