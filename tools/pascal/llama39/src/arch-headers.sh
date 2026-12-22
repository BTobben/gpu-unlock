    sed -i -E '/ (cospi|sinpi|rsqrt)f?\((double|float) [a-zA-Z0-9_]+\);/s/\);/) noexcept;/' cuda/include/crt/math_functions.h
