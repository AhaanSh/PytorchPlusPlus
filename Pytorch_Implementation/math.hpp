#pragma once 

#include "storage.hpp"
#include "tensor.hpp"
#include <vector> 

//print function -- operator overload to support normal cout 
inline std::ostream& operator<<(std::ostream& os, const Tensor& t) {
    if (t.numel() == 0) {
        os << "{}"; 
        return os; 
    } 

    std::vector<int64_t> idx(t.dim(), 0); 
    bool valid = true; 
    while (valid) {
        //before each element print an opening brace for each idx that is 0
        for (int64_t i = static_cast<int64_t>(idx.size()) - 1; i >= 0; i--) {
            if (idx[i] == 0) os << "{"; 
            else break; 
        }

        //print element  
        os << t(idx); 

        //check for closing braces
        for (int64_t i = static_cast<int64_t>(idx.size()) - 1; i >= 0; i--) {
            if (idx[i] == t.getShape()[i] - 1) os << "}"; 
            else break; 
        }
        valid = Tensor::walkIdx(idx, t.getShape()); 
        if (valid) os << ", "; 
    }

    return os; 
}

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