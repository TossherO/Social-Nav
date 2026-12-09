#include "vertical_prior.h"

#include <cassert>

int main()
{
    const roll::SurveyedSlope ramp{{{0.f, 0.f}, {2.f, 0.f}, {2.f, 5.f}, {0.f, 5.f}}, {0.f, .06f}, 5.};
    const roll::SurveyedSlope reversed{ramp.polygon, -ramp.gradient, 5.};
    assert(!ramp.contains({1.f, 2.f}, 4.99));
    assert(ramp.contains({1.f, 2.f}, 5.));
    assert(!ramp.contains({1.f, -1.f}, 5.));
    assert(!ramp.contains({2.1f, 2.f}, 5.));
    assert(ramp.priorScale({1.f, 2.f}, 4.99) == 1.f);
    assert(ramp.priorScale({1.f, 2.f}, 5.) < .04f);
    assert(ramp.priorScale({1.f, -1.f}, 5.) > .5f);
    assert(ramp.priorScale({1.f, -1.f}, 5.) < .6f);
    assert(ramp.priorScale({1.f, 6.f}, 5.) == reversed.priorScale({1.f, 6.f}, 5.));
    assert(ramp.priorScale({1.f, -2.f}, 5.) == 1.f);
    assert(ramp.priorScale({2.1f, 2.f}, 5.) == 1.f);
}
