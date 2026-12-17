#include "LocalizationGate.h"
#include <cassert>

int main() {
    LocalizationGate gate;
    gate.enabled = true;
    gate.confirmationMatches = 1;
    gate.regions = {{{-10,-10},{10,-10},{10,10},{-10,10}}};
    Eigen::Affine3f identity = Eigen::Affine3f::Identity();
    assert(gate.begin(identity));
    assert(gate.accept(identity,identity,identity,.9,.01));
    assert(gate.rejectionMask == 0);
    assert(gate.begin(identity));
    assert(!gate.accept(identity,identity,identity,.2,.3));
    assert(gate.reason == "coverage_match_quality_rejected");
    assert(gate.rejectionMask == (2u | 4u));
    Eigen::Affine3f moved=identity;
    moved.translation().x()=1.;
    assert(gate.begin(identity));
    assert(!gate.accept(identity,moved,identity,.9,.01));
    assert(gate.rejectionMask == 16u);
    Eigen::Affine3f tilted=identity;
    tilted.linear()=Eigen::AngleAxisf(5.3f*3.14159265358979323846f/180.f,Eigen::Vector3f::UnitX()).toRotationMatrix();
    assert(gate.begin(identity));
    assert(!gate.accept(identity,tilted,identity,.94,.04));
    assert(gate.rejectionMask == 128u);
    gate.maxGravity=6.*3.14159265358979323846/180.;
    assert(gate.begin(identity));
    assert(gate.accept(identity,tilted,identity,.94,.04));

    constexpr double degree = 3.14159265358979323846 / 180.;
    gate.maxGravity = 8. * degree;
    tilted.linear() = Eigen::AngleAxisf(8.4 * degree, Eigen::Vector3f::UnitX()).toRotationMatrix();
    assert(gate.begin(identity));
    assert(!gate.accept(identity, tilted, identity, .94, .04));
    assert(gate.rejectionMask == 128u);
    assert(gate.begin(identity));
    assert(gate.accept(identity, tilted, identity, .94, .04, 9. * degree));
    assert(gate.begin(identity));
    assert(!gate.accept(identity, tilted, identity, .20, .04, 9. * degree));
    assert(gate.rejectionMask == 2u);

    // The seed protects initialization only. A later re-entry must not reset
    // the confirmed gravity reference and allow incremental tilt drift.
    gate.reset();
    gate.confirmationMatches = 2;
    auto pitch = [&](double degrees) {
        return Eigen::Affine3f(Eigen::AngleAxisf(degrees * degree, Eigen::Vector3f::UnitY()));
    };
    auto match = [&](double predicted, double measured) {
        assert(gate.begin(pitch(predicted)));
        return gate.accept(pitch(predicted), pitch(measured), identity, .95, .02);
    };
    assert(!match(0, 4));
    assert(!match(4, 9) && gate.rejectionMask == 128u);
    assert(!match(0, 4));
    assert(match(4, 4));
    assert(match(4, 10));
    gate.missing();
    assert(!match(10, 10));
    assert(match(10, 10));
    assert(!match(10, 13) && gate.rejectionMask == 128u);
    gate.reset();
    assert(!match(0, 8.4) && gate.rejectionMask == 128u);
}
