#pragma once 

#include "storage.hpp"
#include "tensor.hpp"
#include <vector> 

//helper for later operations 
inline Tensor opHelper(const Tensor& a, const Tensor& b, const std::function<float(float, float)>& op) {
    if (a.getShape() != b.getShape()) throw std::invalid_argument("shape of Tensor a does not match Tensor b"); 
    Tensor ans = Tensor::zeros(a.getShape()); 
    if (a.numel() == 0) return ans; 

    std::vector<int64_t> idx(a.dim(), 0); 
    bool valid = true; 
    while (valid) {
        //call op on the current idx 
        ans(idx) = op(a(idx), b(idx)); 
        valid = Tensor::walkIdx(idx, a.getShape()); 
    }

    return ans; 
}

//+ overload 
inline Tensor operator+(const Tensor& a, const Tensor& b) {
    return opHelper(a, b, std::plus<float>{}); 
}

//- overload 
inline Tensor operator-(const Tensor& a, const Tensor& b) {
    return opHelper(a, b, std::minus<float>{}); 
}

//* overload 
inline Tensor operator*(const Tensor& a, const Tensor& b) {
    return opHelper(a, b, std::multiplies<float>{}); 
}

// / overload 
inline Tensor operator/(const Tensor& a, const Tensor& b) {
    return opHelper(a, b, std::divides<float>{}); 
}

//helper for broadcasting -- need to update opHelper after implemented 
inline Tensor broadcasting(const Tensor& a, const Tensor& b) {
    return; 
}