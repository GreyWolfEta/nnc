#include "nn.h"



//
// @todo:
//
//
//
//  This file is a mess full of some not working things right now.
//      Needs to be cleaned properly...
//
//
//                       _
//                      /_`\ 
//                      )"/ )
//                      (`(,(
//                      ./_.')
//                    _.`-;-'\ 
//                  .'/  /___/
//                .' /   / //
//             __/_.'    |(\`\ 
// --jgs''-- /'_.]--''- _\| `-| ---''''---....--'
//           `"""'      `""  `
// ------------------------------------------------
//
//        (ascii from: https://asciiart.website/art/6024)
//
//
//


// ──────────────────────────────────── MATH





// 
// Activation Function
// ~~~~~~~~~~~~~~~~~~~
//  a1 = s(w * a0 + b)  ← this 's'
//
// Follows equation:
// 
//  y = M_top / ( 1 + 1 / e^{ x * k } ) - (M_top - M_bot) / 2
//
// where:
//  - M are asymtotes ("maximum" and "minimum")
//  - x is neuron
//  - k is a kind of bias for this act. func.
//
double activation_function(double x, double k)
{
    // @fixme:  make the function less steeper for large 'k'
    //          f.e.: change it to k/2M, or something like that
    return ((
        (double)
        DOUBLE_ASYMPTOTE_TOP                            //        M_top
        /                                               // -------------------  
        (1 + ((double)1.0 / exp(x * k)))                //  1 +  1 / e^{ -xk }
    )                                                   // 
    - // minus!                                         //      minus
    (                                                   //  
        (double)                                        // 
        (DOUBLE_ASYMPTOTE_TOP - DOUBLE_ASYMPTOTE_BOT)   //   ΔM
        /                                               // ------
        2.0                                             //    2
    )
    );
}

// 
// Partial differrentiation of activation function with respect to 'x':
//
//  dy/dx = M * (??)
//
double activation_function_dx(double x, double k)
{
    // @todo: implement ds/dx
    //
    // Actually, I am not really satisfied with current activation function
    // because for large 'k' it's too steep.
    //
    double e = exp(k * x);
    return DOUBLE_ASYMPTOTE_TOP * (
            (double)(k * e)
            /
            pow((1 + e), 2)
            );
}

// 
// Partial differrentiation of activation function with respect to 'k':
//
//  dy/dx = M * (??)
//
double activation_function_dk(double x, double k)
{
    // @todo: implement ds/dk
}


// Calculate cost function
void cost(NN* nn, uint64_t correct_len, double* correct, uint64_t dst_len, double* dst)
{
    // @todo
}

// Apply softmax to output layer
void softmax(NN* nn)
{
    // @todo
}


// ──────────────────────────────────── MAIN CODE

int main( void)
{
    srand(time(NULL));

    NN nn;
    uint32_t layers[] = {
        2, 2
    };
    uint64_t len = sizeof(layers)/sizeof(uint32_t);

    init_nn(&nn, 1, len, layers, 2);

    printf("NN: ");
    for (uint64_t i = 0; i < nn.meta.len; ++i) {
        printf("%lu ", nn.meta.layers[i]);
    }
    printf("\n");

    double input[] = { 1, -1 };


    set_input(&nn, 1, input);
    print_nn(&nn);
    fwd_pass(&nn);

    double output[2];
    uint64_t out_len = sizeof(output)/sizeof(double);
    rtr_data(&nn, out_len, output);

    printf("result:\n");
    for (uint64_t i = 0; i < out_len; ++i)
    {
        printf("    %lu: %lf\n", i, output[i]);
    }
    printf("/result\n");


    free_nn(&nn);
    return 0;
}


