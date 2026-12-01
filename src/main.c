#include "nn.h"


int main( void)
{
    srand(time(NULL));


    uint32_t layers[] = { 4, 4 };
    uint64_t layers_len = sizeof(layers)/sizeof(uint32_t);

    NN nn;
    init_nn(&nn, 2, layers_len, layers, 2);


    double input[] = { 1, -1 };
    double input_len = sizeof(input)/sizeof(double);
    double output[2];
   
    set_input(&nn, input_len, intput);
    fwd_pass(&nn);
    rtr_data(&nn, 2, output);
    


    free_nn(&nn);
    return 0;
}
