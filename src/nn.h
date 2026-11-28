#ifndef NN_H
#define NN_H


#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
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
    double (*fn_activation_function)(double);       // = default_fn_activation_function
    double (*fn_cost)(double);                      // = default_fn_cost
    double (*fn_softmax)(double);                   // = default_fn_softmax

    // differentiated functions:
    double (*dfn_activation_function)(double);      // = default_dfn_activation_function
    double (*dfn_cost)(double);                     // = default_dfn_cost
    double (*dfn_softmax)(double);                  // = default_dfn_softmax
} NN;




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
void bck_prop(NN* nn, uint64_t cost_len, double* cost_vector);



// ──────────────────────────────────── MATH
// @todo: add proper descriptions for:

double random_double(double min, double max);


// 
// Modified sigmoid, follows formula:
//
//
//           MAX          MAX
//  y = ~~~~~~~~~~~~~~ - ~~~~~ 
//        1 + e^-x         2
//
//
// Where `MAX` is maximum value of type `double`.
//
double default_fn_activation_function(double n); // modified sigmoid
double default_fn_cost(double n); // cost
double default_fn_softmax(double n); // softmax
double default_dfn_activation_function(double n); // differentiated modified sigmoid
double default_dfn_cost(double n); // differentiated cost
double default_dfn_softmax(double n); // differentiated softmax


#endif//NN_H
