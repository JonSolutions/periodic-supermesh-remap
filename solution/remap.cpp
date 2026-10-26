#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <iostream>
int main(int argc,char** argv){
    if(argc!=3){std::cerr<<"usage: remap INPUT_JSON OUTPUT_JSON\n";return 2;}
    execlp("python3","python3","/app/remap/src/solver.py",argv[1],argv[2],(char*)nullptr);
    std::cerr << "exec python3 failed: " << std::strerror(errno) << "\n";
    return 127;
}
