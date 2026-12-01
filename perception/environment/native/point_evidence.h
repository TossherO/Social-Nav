#pragma once

#include <cstdint>

enum PointEvidence : uint8_t {
    OrdinaryHit = 0,
    MovablePersonHit = 1,
    UnconfirmedHit = 2
};

// Replace the voxel centre only at the lower boundary, where quantization
// can either promote a ground return or hide a real low obstacle.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double lower_boundary_height(double height, float highest_hit, double ground,
                                    double resolution, double minimum) {
    if(height-resolution*.5<minimum && height+resolution*.5>=minimum)
        return double(highest_hit)-ground;
    return height;
}
