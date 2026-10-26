#include <fstream>
#include <iostream>
#include <string>
int main(int argc,char** argv){
    if(argc!=3){std::cerr<<"usage: remap INPUT_JSON OUTPUT_JSON\n";return 2;}
    std::ofstream f(argv[2]);
    f << "{\"error\":\"two-stage remap not implemented\"}\n";
    return 0;
}
