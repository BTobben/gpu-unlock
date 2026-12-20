#pragma once
// Selected before the server tests from the fully bit-matched sweep.
// 3 probabilities per thread group, two V components for one position,
// four components for two or three positions.
static constexpr int choices17[3] = {15, 18, 18};
static constexpr int profile17(int n){return choices17[n-1];}
