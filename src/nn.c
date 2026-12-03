#include "nn.h"


// ──────────────────────────────────── NN's math default implementations

double random_double(double min, double max)
{
    double range = max - min;
    double div = RAND_MAX / range;
    return min + (rand() / div);
}

// 
// Modified sigmoid, follows formula:
//
//
//           MAX          MAX      MAX * e^x       MAX
//  y = ────────────── - ───── = ────────────── - ─────
//        1 + e^-x         2        1 + e^x         2
//
//
// Where `MAX` is the maximum value of type `double`.
//
double default_fn_activation_function(double x)
{
    double e = exp(x);
    return
        DOUBLE_ASYMPTOTE_TOP *
        ((double)
            e
            /
            (1 + e)
            ) -
        ((double)
                DOUBLE_ASYMPTOTE_TOP
                /
                2
            );
}

//
// Differentiated `default_dfn_activation_function(x)`, follows formula:
//
//              MAX
//  y = ────────────────────
//       e^x * (1 + e^-x)^2
// 
//  Where `MAX` is the maximum value of type `double` and `s` is:
//
double default_dfn_activation_function(double x)
{
    double e = 1.0 / exp(x);
    return ((double)
            (DOUBLE_ASYMPTOTE_TOP * e)
            /
            pow(1 + e, 2)
            );
}


// basic square cost
// returns pointer to output, NULL if error
double* default_fn_cost(uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct)
{
    if (dst_n != n && n != correct_n)
    {
        fprintf(stderr, "Error: cost function requires all buffers to be equal size\n");
        return NULL;
    }
    
    for (uint64_t i = 0; i < n; ++i)
    {
        dst[i] = pow(correct[i] - data[i], 2); 
    }
    return dst;
}


// returns pointer to output, NULL if error
double* default_dfn_cost(uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct)
{
    if (dst_n != n && n != correct_n)
    {
        fprintf(stderr, "Error: differentiated cost function requires all buffers to be equal size\n");
        return NULL;
    }
    
    for (uint64_t i = 0; i < n; ++i)
    {
        dst[i] = 2 * (correct[i] - data[i]); 
    }
    return dst;
}


// @todo: implement softmax
// returns pointer to output, NULL if error
double* default_fn_softmax(uint64_t dst_n, double* dst, uint64_t n, double* data)
{
    if (dst_n != n)
    {
        fprintf(stderr, "Error: softmax function requires all bufers to be equal size\n");
        return NULL;
    }
    double sum = 0;
    for (uint64_t i = 0; i < n; ++i)
    {
    }
    return data;
}

// returns pointer to output, NULL if error
double* default_dfn_softmax(uint64_t dst_n, double* dst, uint64_t n, double* data)
{
    return data;
}



// ──────────────────────────────────── NN FUNCTIONALITY

bool init_nn(NN* nn, uint32_t input, const uint64_t len, uint32_t* layers, uint32_t output)
{
    uint64_t data_len = 0;
    uint64_t layer_count = 2;

    data_len += input;
    for (uint64_t i = 0; i < len; ++i, ++layer_count)
    {
        if (i == 0)
        {
            data_len += input * layers[i] + layers[i] * 3;
        }
        else
        {
            data_len += layers[i - 1] * layers[i] + layers[i] * 3;
        }
    }
    data_len += len > 0 ? layers[len - 1] * output + output * 3: output * 3;
    
    nn->fn_activation_function  = default_fn_activation_function;
    nn->fn_cost                 = default_fn_cost;
    nn->fn_softmax              = default_fn_softmax;
    nn->dfn_activation_function = default_dfn_activation_function;
    nn->dfn_cost                = default_dfn_cost;
    nn->dfn_softmax             = default_dfn_softmax;

    printf("allocating %zu of uint32\n", layer_count);
    nn->meta.len = layer_count;
    nn->meta.layers = malloc(sizeof(uint32_t) * layer_count);

    printf("allocating %zu of doubles\n", data_len);
    nn->in.len = data_len;
    nn->in.data = malloc(sizeof(double) * data_len);

    if (!nn->meta.layers || !nn->in.data)
    {
        fprintf(stderr, "Error! Cannot allocate enough memory\n");
        return 1;
    }

    printf("allocated, setting the neural network\n");
    for (uint64_t i = 0; i < len; ++i)
    {
        printf("L:%u (%lu)\n", layers[i], i);
        nn->meta.layers[i+1] = layers[i];
    }
    nn->meta.layers[0] = input;
    nn->meta.layers[nn->meta.len - 1] = output;

    printf("randomizing nn\n");
    for (uint64_t i = 0; i < nn->in.len; ++i)
    {
        nn->in.data[i] = random_double(-10, 10);// (-DBL_MIN/2, DBL_MAX/2);
    }
    return 0;
}


void free_nn(NN* nn)
{
    // free allocated data
    // - maybe i should add some safety NULL-check, but not now (i trust current myself) 
    free(nn->meta.layers);
    free(nn->in.data);
}




// ────────────────────────────────────

void print_nn(NN* nn)
{
    printf("NN:\n");
    for (uint64_t i = 0; i < nn->in.len; ++i)
    {
        printf("    %.2lu: %lf\n", i, nn->in.data[i]);
    }
}

// set input layer
bool set_input(NN* nn, uint64_t len, double* data)
{
    if (nn->meta.layers[0] != len)
    {
        fprintf(stderr, "set_input: error: input.len != actual number of input neurons\n");
        return 1;
    }
    printf("input set to:");
    for (uint64_t i = 0; i < len; ++i)
    {
        // `nn->in.data` starts with first input layer, therefore this is ok
        nn->in.data[i] = data[i];
        printf("    [%lu]: %lf\n", i, nn->in.data[i]);
    }
    return 0;
}

// Foward pass
void fwd_pass(NN* nn)
{
    uint64_t len_L = nn->meta.len; // number of layers


    //
    // These store number of neurons in a source and target layer.
    //
    //      `count_N0` ...  stores number of neurons in the previous layer
    //      `count_N1` ...  stores number of neurons in the next layer
    //
    // From these two, the memory layout of weights, biases and pre-activation layers.
    //
    uint32_t count_N0; 
    uint32_t count_N1;  
    
    // inside of the network's data
    uint64_t data_len = nn->in.len;
    uint64_t idx_base = 0;

    for (uint64_t l = 0; l < len_L - 1; ++l)
    {
        printf("Layer: %lu/%lu\n", l + 1, len_L - 1);   

        // because there's for each neuron: 1 bias, 1 result of act. func. 
        count_N0 = nn->meta.layers[l];
        count_N1 = nn->meta.layers[l + 1];

        printf("    N0 = %u\n    N1 = %u\n", count_N0, count_N1);

        uint64_t idx_n0 = idx_base;                             // index of actual neuron layer
        uint64_t idx_w  = idx_base + count_N0;                  // index of weights
        uint64_t idx_b  = idx_w + count_N0 * count_N1;          // index of biases
        uint64_t idx_n1 = idx_w + count_N1;                     // index of the next pre-activated neuron layer
                                                                //          (before activation_function)

        printf("    idx_n0 = %lu\n", idx_n0);
        printf("    idx_w  = %lu\n", idx_w);
        printf("    idx_b  = %lu\n", idx_b);
        printf("    idx_n1 = %lu\n", idx_n1);

        // 
        // preparing next neuron layer for sum of values from previous layer
        //
        for (uint32_t n1 = 0; n1 < count_N1; ++n1)
        {
            nn->in.data[n1 + idx_n1] = 0;
        }


        // 
        // ===========================
        //  MATRIX N-W-N CALCULATION
        // ===========================
        //
        //      The weight matrix is stored with all the vectors at one place together (nn->in.data). Matricies are row-major and
        //  rows are stored next to each other just as vectors are. For example, suppose a small neural network containing three
        //  layers with just six neurons:
        //          
        //                             
        //            N -+-- O  
        //          /   X  /      I ... input           -, /, \, X, + ... wires
        //        I-- N   X       N ... neuron
        //          \   X  \      O ... output
        //            N -+-- O                                                  ,   
        //                      
        // 
        //  is encoded as: `IWWWNNNZZZWWWWWWOOZZ`, where series of Z represents previous neuron vector, but after activation function,
        //  and series of W represents weights.
        //
        // previous layer's neuron
        for (uint32_t n0 = 0; n0 < count_N0; ++n0)
        {
            /* printf("    n0 = %lu (~%f)\n", n0, nn->in.data[n0 + idx_n0]); */
            // next layer's neuron
            for (uint32_t n1 = 0; n1 < count_N1; ++n1)
            {
                /* printf("        d[n1] += d[n0] * d[w = %lu]=~ %lf\n", n0, nn->in.data[n0 + idx_n0], n1 + idx_w + (n1 * count_N1), nn->in.data[n1 + idx_w + (n1 * count_N1)]); */
                // 
                // --------------------------------------------------------------------------------  next target layer of neurons, these neurons store values before applying activ. func.
                // |                         ------------------------------------------------------  value of the previous layer (values from activation function)
                // |                         |                         ----------------------------  weights between these two layers
                // |                         |                         |       --------------------  target pre-activated neuron in the next layer
                // |                         |                         |       |    ---------------  points to the first weight stored in this "weight layer"
                // |                         |                         |       |    |          ----  shifts pointer of weights to group of weights of the appropriate neuron
                // |                         |                         |       |    |          |      
                // V                         V                         V       V    V          V      
                // pre-activation layer  +=  prevous activated layer * weights[n1 + base_idx + offset]
                nn->in.data[n1 + idx_n1] += nn->in.data[n0 + idx_n0] * nn->in.data[n1 + idx_w + n0 * count_N1];
            }
        }

        // 
        // ==============================================
        //  ADD BIASES AND APPLYING ACTIVATION FUNCTION
        // ==============================================
        //
        for (uint32_t n1 = 0; n1 < count_N1; ++n1)
        {
            // set neuron layer *after* activation
            // n1 (index) + offset (idx_n1 + count_N1)
            nn->in.data[n1 + idx_n1 + count_N1] = nn->fn_activation_function(
                        (nn->in.data[n1 + idx_n1] + nn->in.data[n1 + idx_b])   // wn + b
                    );
        }

        // set next base
        idx_base = idx_n1 + count_N1;
    }
}




// Retrieve data from ouput layer in NN and apply function to make it probabilistic
void rtr_data(NN* nn, uint64_t dst_len, double* dst)
{
    for (uint64_t i = 0, max = nn->meta.layers[nn->meta.len - 1]; i < dst_len && i < max; ++i)
    {
        dst[i] = nn->in.data[nn->in.len - max + i];
    }
}




// Do backpropagation
void bck_prop(NN* nn, double *dnn, uint64_t d_cost_len, double* d_cost_vector)
{
    if (nn->meta.layers[nn->meta.len - 1] != d_cost_len)
    {
        fprintf(stderr, "Error: invalid cost vector's length\n");
        return;
    }

    for (uint64_t m = nn->meta.layers[nn->meta.len - 1]; m > 0; --m)
    {
        dnn[nn->in.len - m] = d_cost_vector[m];
    }

    // counting backwards (from max to 0)
    uint64_t idx_base = nn->in.len; // - 1;
                                    //  This `- 1;` is not necessary, because I am already poiting to
                                    //  first neuron but in non-existing memory. Later I am subtracting
                                    //  countN1, which moves the "pointer" to the first neuron in that layer.
                                    //  Otherwise it would point to the last item of previous layer.
    
    for (uint64_t l = nn->meta.len - 1; l > 0; --l)
    {
        uint64_t countN1 = nn->meta.layers[l];
        uint64_t countN0 = nn->meta.layers[l - 1];

        // z = neuron after  activation
        // n = neuron before activation
        //  z = s(n)
        //
        uint64_t idx_z1 = idx_base - countN1; // + 1;
        uint64_t idx_n1 = idx_z1 - countN1;
        uint64_t idx_b  = idx_n1 - countN1;
        uint64_t idx_w  = idx_b - (countN1 * countN0);
        uint64_t idx_z0 = idx_w - countN0;

        for (uint64_t n1 = 0; n1 < countN1; ++n1)
        {
            // @todo
            double tmp_dn1 = dnn[idx_n1 + n1] = nn->dfn_activation_function(nn->in.data[idx_z1 + n1]) * nn->in.data[idx_z1 + n1];
            dnn[idx_b + n1] = tmp_dn1;
            
            for (uint64_t n0 = 0; n0 < countN0; ++n0)
            {
                dnn[n1 + idx_w + n0 * countN1]  = tmp_dn1 * nn->in.data[idx_z0 + n0];
                dnn[idx_z0 + n0]                = tmp_dn1 * nn->in.data[n1 + idx_w + n0 * countN1];
            }

            //                              ... oh, i cant think
            //                                      lets use modern technology
            //                                              called paper & pencil
            //                                                            next time :)
        }

        idx_base = idx_z0;
    }
}



// 
// @idea:   What if I store all differentiations and after that I would add it to neural network?
//          It will change a little bit, because instead of calculate gradient and then add it to network,
//          it would use the same network with the same weights & biases and then change it.
//          Another advatage: I could use pthreads to speed up training.
//          Disadvatage: it would eat a lot of memory, but lets try it.
//                                                               
//                                                               (not implemented yet though)
//
void train(NN* nn, uint64_t correct_len, double* correct_matrix)
{
    // need litle bit of storage memory there...
    //      ...just enough to fit two whole networks :D
    double* dnn = (double*)malloc(sizeof(double) * nn->in.len * 2); // storage for gradient calculation, resp. partial derivations

    

    bck_prop(nn, dnn, cost_len, cost); // @todo: cost_len, cost undefined

    free(dnn);
}

