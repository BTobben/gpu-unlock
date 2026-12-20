// The same entry point as llama.cpp b13525 tools/completion/main.cpp.
int llama_completion(int argc,char **argv);
int main(int argc,char **argv) {return llama_completion(argc,argv);}
