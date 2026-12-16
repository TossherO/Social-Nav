#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Core>

namespace roll {

struct SurveyedSlope {
    std::vector<Eigen::Vector2f> polygon;
    Eigen::Vector2f gradient;
    double measuredThrough;
    std::vector<Eigen::Vector2f> gravityPolygon;

    bool contains(const Eigen::Vector2f& position, double stamp) const
    {
        if (stamp < measuredThrough)
            return false;
        const auto& vertices = gravityPolygon.empty() ? polygon : gravityPolygon;
        bool inside = false;
        for (size_t i = 0, j = vertices.size()-1; i < vertices.size(); j = i++) {
            const auto& a = vertices[j];
            const auto& b = vertices[i];
            if ((a.y() > position.y()) != (b.y() > position.y()))
                inside ^= position.x() < a.x() + (b.x()-a.x())*(position.y()-a.y())/(b.y()-a.y());
        }
        return inside;
    }

    float priorScale(const Eigen::Vector2f& position, double stamp) const
    {
        if (stamp < measuredThrough)
            return 1.f;

        // Extend only along the local slope, so adjacent level paths keep
        // the same prior even when they pass close to a ramp.
        const float grade = gradient.norm();
        const Eigen::Vector2f along = gradient / grade;
        const Eigen::Vector2f across(-along.y(), along.x());
        bool inside = false;
        float distance = std::numeric_limits<float>::infinity();
        for (size_t i = 0, j = polygon.size()-1; i < polygon.size(); j = i++) {
            const Eigen::Vector2f first = polygon[j] - position;
            const Eigen::Vector2f second = polygon[i] - position;
            const float a = first.dot(across), b = second.dot(across);
            if ((a > 0.f) == (b > 0.f))
                continue;
            const float crossing = (first + a / (a - b) * (second - first)).dot(along);
            inside ^= crossing > 0.f;
            distance = std::min(distance, std::abs(crossing));
        }

        constexpr float transitionM = 2.f;
        constexpr float startGrade = 0.035f, fullGrade = 0.055f, minimumScale = 0.03f;
        const float proximity = inside ? 1.f : std::max(0.f, 1.f - distance / transitionM);
        const float slope = std::clamp((grade - startGrade) / (fullGrade - startGrade), 0.f, 1.f);
        return 1.f - (1.f - minimumScale) * slope * proximity;
    }
};

}  // namespace roll
