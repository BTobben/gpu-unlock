#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
// Instrumented builds only. The caller creates a fresh, private audit file.
static void trace30(const void *p,size_t n){
    if(const char *log=std::getenv("TRACE20")){
        auto name=std::string(log)+".states";
        FILE *f=fopen(name.c_str(),"ab");
        if(!f || fwrite(p,1,n,f)!=n || fclose(f))abort();
    }
}
