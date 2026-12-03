#ifndef NN_H
#define NN_H


#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <time.h>




/*
 * Fun Neural Network In C
 * ~~~~~~~~~~~~~~~~~~~~~~~
 *
 * This struct contains all the infromation dda
 *
 *  `meta`  "metadata"  information about neural network
 *  `in`    "inside"    its actual data (neurons, weights & biases)
 *
 *
 * Pointers to functions provide modularity, so its possible to implement custom
 * activation function, cost function and softmax, but it is necesity to also provide
 * their differentiations.
 * 
 */
typedef struct {
    struct {
        uint64_t  len;
        uint32_t* layers;
    } meta;
    struct {
        uint64_t len;
        double* data;
    } in;

    // functions:
    double  (*fn_activation_function) (double x); // = default_fn_activation_function
    double  (*dfn_activation_function)(double x); // = default_dfn_activation_function

    double* (*fn_cost) (uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct); // = default_fn_cost
    double* (*dfn_cost)(uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct); // = default_dfn_cost

    double* (*fn_softmax) (uint64_t dst_n, double* dst, uint64_t n, double* data); //  = default_fn_softmax
    double* (*dfn_softmax)(uint64_t dst_n, double* dst, uint64_t n, double* data); //  = default_dfn_softmax
} NN;



typedef _Bool bool;


// 
// Two horizontal asymptotes for an activation function to make it
// impossible for `double` to overflow, basically you can compute in
// "float", but it is stored in double, so there's space for squishing
// large numbers to smaller ones.
//
// ps: I really hope my math won't fail me...
//
static const double DOUBLE_ASYMPTOTE_TOP =  DBL_MAX;
static const double DOUBLE_ASYMPTOTE_BOT = -DBL_MAX;



// ──────────────────────────────────── NN API
// @todo: add descriptions for:

bool init_nn(NN* nn, uint32_t input, const uint64_t len, uint32_t* layers, uint32_t output);
void free_nn(NN* nn);
void print_nn(NN* nn);
bool set_input(NN* nn, uint64_t len, double* data);
void fwd_pass(NN* nn);
void rtr_data(NN* nn, uint64_t dst_len, double* dst);
void bck_prop(NN* nn, double* dnn, uint64_t d_cost_len, double* d_cost_vector);
void train(NN* nn, uint64_t correct_len, double* correct_matrix); // ex.: 2 input, 3 output, 3 tests -> Mat5x3 (rol-major, 2+3 i/o x 3 tests): 
                                                                  //    correct_len    = 15
                                                                  //    correct_matrix = &{ I1, I1, O1, O1, O1, I2, I2, O2, O2, O2, I3, I3, O3, O3, O3 }



// ──────────────────────────────────── MATH
// @todo: add proper descriptions for:

double  random_double(double min, double max);
double  default_fn_activation_function (double n);   // modified sigmoid
double  default_dfn_activation_function(double n);   // differentiated modified sigmoid
double* default_fn_cost     (uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct); // cost
double* default_dfn_cost    (uint64_t dst_n, double* dst, uint64_t n, double* data, uint64_t correct_n, double* correct); // differentiated cost
double* default_fn_softmax  (uint64_t dst_n, double* dst, uint64_t n, double* data); // softmax
double* default_dfn_softmax (uint64_t dst_n, double* dst, uint64_t n, double* data); // differentiated softmax


#endif//NN_H
