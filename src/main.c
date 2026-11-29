#include "nn.h"


int main( void)
{
    srand(time(NULL));


    uint32_t layers[] = { 4, 4 };
    uint64_t layers_len = sizeof(layers)/sizeof(uint32_t);

    NN nn;
    init_nn(&nn, 2, layers_len, layers, 2);
    
    free_nn(&nn);
    return 0;
}
