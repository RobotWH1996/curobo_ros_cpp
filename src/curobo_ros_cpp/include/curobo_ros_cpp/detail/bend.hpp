// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/detail/c2_path.hpp"
#include "curobo_ros_cpp/native_planner.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"

namespace curobo_ros_cpp::detail {
// Screen wrists independently against the moving opposite arm. Only modify
// simultaneous overshoots. The combined curve still needs full validation.
template <class Check>
Trajectory ease_wrist_reversals(const Trajectory &path, const std::vector<WristCouplingColumns> &wrists,
                                const DynamicLimits &limits, size_t capacity, double dt, Check check) {
  const auto &points = path.points;
  if (points.size() < 3 || wrists.size() != 2) return Trajectory();
  const double total = seconds(points.back().time_from_start);
  struct Axis {
    size_t joint;
    double origin, delta, delay;
    AxisTiming timing;
  };
  std::array<std::vector<Axis>, 2> arms;
  for (size_t side = 0; side < arms.size(); ++side) {
    for (size_t j : {wrists[side].j6, wrists[side].j7}) {
      const double start = points.front().positions[j], d = points.back().positions[j] - start;
      double before = 0., beyond = 0.;
      for (const auto &p : points) {
        const double moved = std::copysign(1., d) * (p.positions[j] - start);
        before = std::max(before, -moved);
        beyond = std::max(beyond, moved - std::abs(d));
      }
      if (std::max(before, beyond) <= 1.e-5) continue;
      const double r = std::max(std::abs(d), 1.e-6);
      auto timing = AxisTiming::solve(limits.velocity[j]/r, limits.acceleration[j]/r, limits.jerk[j]/r);
      timing.align_to_grid(dt);
      if (timing.total > total) continue;
      // A backswing at departure can wait. An overshoot at arrival can finish early.
      arms[side].push_back({j, start, d, before >= beyond ? total - timing.total : 0., timing});
    }
    if (arms[side].empty()) return Trajectory();
  }
  // Blend toward a monotone S-curve in one GPU batch. Preserve the original
  // time grid, both boundary states, and every non-reversing joint.
  constexpr size_t levels = 8;
  const size_t n = std::min(points.size()-2, capacity / (levels * arms.size()));
  if (!n) return Trajectory();
  const size_t dof = path.joint_names.size();
  std::vector<float> rows;
  rows.reserve(n * levels * arms.size() * dof);
  for (const auto &arm : arms) {
    for (size_t level = 1; level <= levels; ++level) {
      for (size_t k = 1; k <= n; ++k) {
        const auto &p = points[k * (points.size()-1) / (n+1)];
        const size_t base = rows.size();
        rows.insert(rows.end(), p.positions.begin(), p.positions.end());
        for (const auto &a : arm) {
          const auto x = a.timing.at(seconds(p.time_from_start) - a.delay);
          rows[base+a.joint] += (a.origin + a.delta*x.q - p.positions[a.joint]) * level / levels;
        }
      }
    }
  }
  const auto bad = check(rows.data(), rows.size()/dof);
  Trajectory eased;
  for (size_t side = 0; side < arms.size(); ++side) {
    for (size_t level = levels; level; --level) {
      const auto first = bad.begin() + (side*levels + level-1)*n;
      if (std::any_of(first, first+n, [](auto f){ return f != 0; })) continue;
      if (eased.points.empty()) eased = path;
      const double weight = double(level)/levels;
      for (size_t k = 1; k+1 < points.size(); ++k) {
        auto &p = eased.points[k];
        for (const auto &a : arms[side]) {
          const auto j = a.joint;
          const auto x = a.timing.at(seconds(p.time_from_start) - a.delay);
          p.positions[j] += weight*(a.origin + a.delta*x.q - p.positions[j]);
          p.velocities[j] += weight*(a.delta*x.v - p.velocities[j]);
          p.accelerations[j] += weight*(a.delta*x.a - p.accelerations[j]);
        }
      }
      break;
    }
  }
  return eased;
}

struct Bend {
  size_t index;
  std::vector<float> mid;
  double cost;
  std::vector<float> second{};
};

struct BlockedBend {
  Bend bend;
  int hits;
  float first, last;
};

enum class BendPass { Ordinary, Guided, Interval, Adaptive };

// One solve, same start, scene and fixed goal or first IK batch only. Never share with
// parked-arm probes, another IK batch or the final trajectory validator.
struct BendScreen {
  std::vector<BlockedBend> blocked;
  std::map<std::pair<size_t, std::vector<float>>, int> counts;
};

// Search a single internal bend on the joint chord. Corresponding joints
// advance or lag together, each in its own direction. No via request or stop.
template <class Check, class Tilt>
std::vector<Bend> rank_bends(const std::vector<float> &start, const std::vector<std::vector<float>> &ends,
                             const std::vector<std::string> &names,
                             const std::map<std::string, std::vector<std::string>> &groups,
                             const DynamicLimits &limits, size_t capacity, bool carrying, Check check,
                             bool refine, bool c2_only, BendPass pass_kind, BendScreen *history,
                             const std::vector<float> &lower, const std::vector<float> &upper, Tilt tilt) {
  const size_t steps = c2_only && pass_kind == BendPass::Interval ? 95 :
                       names.size() == 7 || pass_kind == BendPass::Interval ? 47 : 15;
  const size_t batch = capacity / steps;
  if (!batch) return {};
  const auto dof = names.size();
  std::vector<std::vector<size_t>> axes;
  for (const auto &arm : wrist_coupling_columns(names, groups)) {
    const auto cols = arm_columns(names, groups.at(std::string(arm.arm)));
    if (axes.size() < cols.size()) axes.resize(cols.size());
    for (const auto &col : cols)
      axes[col.axis].push_back(col.column);
  }
  std::vector<float> rows(steps * dof);
  std::vector<Bend> choices, clear;
  const auto cost = [&](const auto &mid, const auto &q) {
    double v1 = 0., v2 = 0., travel = 0.;
    for (size_t j = 0; j < dof; ++j) {
      const double a = std::abs(mid[j] - start[j]) / limits.velocity[j];
      const double b = std::abs(q[j] - mid[j]) / limits.velocity[j];
      v1 = std::max(v1, a);
      v2 = std::max(v2, b);
      travel += a + b;
    }
    return v1 + v2 + travel / dof;
  };
  // The same GPU check is used for both the initial bends and the local search.
  auto screen = [&](const std::vector<Bend> &paths, size_t begin, size_t samples, int parked = -1) {
    const size_t count = std::min(capacity / samples, paths.size() - begin);
    rows.resize(count * samples * dof);
    float *dst = rows.data();
    for (size_t i = begin; i < begin + count; ++i) {
      const auto &b = paths[i];
      for (size_t k = 1; k <= samples; ++k) {
        const float u = float(k) / (samples + 1);
        const auto &from = u < .5F ? start : ends[b.index];
        for (size_t j = 0; j < dof; ++j)
          *dst++ = from[j] + (b.mid[j] - from[j]) * 2 * std::min(u, 1 - u);
        if (parked >= 0)
          for (auto &axis : axes)
            (dst - dof)[axis[parked]] = start[axis[parked]];
      }
    }
    return check(rows.data(), count * samples);
  };
  if (pass_kind == BendPass::Interval || pass_kind == BendPass::Guided) {
    if (axes.empty() || std::any_of(axes.begin(), axes.end(), [](const auto &a) { return a.size() != 2; }))
      return {};
    const auto cheaper = [](const Bend &a, const Bend &b) { return a.cost < b.cost; };
    for (size_t i = 0; i < ends.size(); ++i) {
      const auto &q = ends[i];
      std::vector<const BlockedBend *> ranked;
      for (const auto &item : history->blocked)
        if (item.bend.index == i)
          ranked.push_back(&item);
      std::stable_sort(ranked.begin(), ranked.end(), [](auto a, auto b) {
        if (a->hits != b->hits)
          return a->hits < b->hits;
        return a->last - a->first < b->last - b->first;
      });
      std::vector<size_t> active;
      for (const auto *item : ranked) {
        for (size_t j = 0; j < axes.size(); ++j) {
          const auto col = axes[j].front();
          if (std::abs(item->bend.mid[col] - .5f * (q[col] + start[col])) < .01f)
            continue;
          if (std::find(active.begin(), active.end(), j) == active.end())
            active.push_back(j);
        }
        if (active.size() == 2)
          break;
      }
      if (active.empty())
        continue;
      if (pass_kind == BendPass::Guided) {
        for (size_t axis : active) {
          for (float t : {.25f, .375f, .5f, .625f, .75f}) {
            for (float offset : {-.75f, -.625f, -.5f, -.375f, .375f, .5f, .625f, .75f}) {
              auto mid = start;
              for (size_t j = 0; j < dof; ++j)
                mid[j] += t * (q[j] - start[j]);
              for (auto j : axes[axis])
                mid[j] =
                    std::clamp(mid[j] + offset * std::copysign(1.f, q[j] - start[j]), lower[j], upper[j]);
              if (!history->counts.count({i, mid}))
                choices.push_back({i, mid, cost(mid, q)});
            }
          }
        }
        continue;
      }
      // On a fixed joint return the endpoint cannot switch IK branches. Allow
      // every joint to supply a bend, including close to either endpoint.
      if (!refine) {
        active.clear();
        for (size_t a = 0; a < axes.size(); ++a)
          active.push_back(a);
      }
      std::array<std::vector<Bend>, 2> free;
      for (size_t side = 0; side < 2; ++side) {
        std::vector<Bend> trials;
        for (auto a : active) {
          for (float t : {.125f, .25f, .375f, .5f, .625f, .75f, .875f}) {
            if (refine && (t < .25f || t > .75f))
              continue;
            for (float d : {-.75f, -.625f, -.5f, -.375f, .375f, .5f, .625f, .75f}) {
              auto mid = start;
              for (size_t j = 0; j < dof; ++j)
                mid[j] += t * (q[j] - start[j]);
              auto j = axes[a][side];
              mid[j] = std::clamp(mid[j] + d * std::copysign(1.f, q[j] - start[j]), lower[j], upper[j]);
              trials.push_back({i, mid, 0.});
            }
          }
        }
        constexpr int rounds = 4;
        for (int round = 0; round < rounds && !trials.empty(); ++round) {
          std::vector<BlockedBend> blocked;
          for (size_t r = 0; r < trials.size(); r += batch) {
            const auto flags = screen(trials, r, steps, 1 - side);
            for (size_t j = 0; j < flags.size() / steps; ++j) {
              auto &b = trials[r + j];
              b.cost = cost(b.mid, q);
              const auto first = flags.begin() + j * steps;
              const int hits = std::count_if(first, first + steps, [](auto f) { return f != 0; });
              if (!hits) {
                b.cost += tilt(side, b.mid, q);
                free[side].push_back(b);
                if (b.cost > 10.)
                  blocked.push_back({b, 0, .5f, .5f});
              } else {
                size_t lo = 0, hi = steps - 1;
                while (!first[lo])
                  ++lo;
                while (!first[hi])
                  --hi;
                blocked.push_back({b, hits, float(lo + 1) / (steps + 1), float(hi + 1) / (steps + 1)});
              }
            }
          }
          // The tilt penalty is only for ranking. Acceptance still checks the complete curve.
          if (std::count_if(free[side].begin(), free[side].end(), [](auto &b) { return b.cost < 10.; }) >=
                  5 ||
              round + 1 == rounds)
            break;
          std::stable_sort(blocked.begin(), blocked.end(), [](auto &a, auto &b) {
            if (a.hits != b.hits)
              return a.hits < b.hits;
            return a.bend.cost < b.bend.cost;
          });
          trials.clear();
          for (size_t k = 0; k < std::min<size_t>(10, blocked.size()); ++k) {
            const auto &seed = blocked[k];
            const float center = .5f * (seed.first + seed.last);
            for (const auto &axis : axes) {
              const size_t j = axis[side];
              for (float delta : {-.25f, -.125f, -.0625f, .0625f, .125f, .25f}) {
                auto b = seed.bend;
                b.mid[j] = std::clamp(b.mid[j] + delta / (1 + round), lower[j], upper[j]);
                trials.push_back(std::move(b));
              }
            }
            auto b = seed.bend;
            for (const auto &axis : axes) {
              const size_t j = axis[side];
              b.mid[j] = std::clamp(b.mid[j] + .25f * (center - .5f) * (q[j] - start[j]), lower[j], upper[j]);
            }
            trials.push_back(std::move(b));
          }
        }
        std::stable_sort(free[side].begin(), free[side].end(), cheaper);
        if (free[side].size() > 8)
          free[side].resize(8);
      }
      for (const auto &a : free[0])
        for (const auto &b : free[1]) {
          auto mid = a.mid;
          for (const auto &axis : axes)
            mid[axis[1]] = b.mid[axis[1]];
          choices.push_back({i, mid, cost(mid, q) + a.cost + b.cost});
        }
    }
    for (size_t i = 0; i < choices.size(); i += batch) {
      const auto flags = screen(choices, i, steps);
      for (size_t j = 0; j < flags.size() / steps; ++j) {
        const auto first = flags.begin() + j * steps;
        auto &b = choices[i + j];
        const int hits = std::count_if(first, first + steps, [](auto x) { return x != 0; });
        if (pass_kind == BendPass::Guided)
          history->counts.emplace(std::make_pair(b.index, b.mid), hits);
        if (!hits)
          clear.push_back(std::move(b));
      }
    }
    std::stable_sort(clear.begin(), clear.end(), cheaper);
    // If the arms are clear separately but cross in the middle, stagger
    // their progress without inserting a stop or changing either endpoint.
    if (pass_kind == BendPass::Interval && clear.empty()) {
      std::stable_sort(choices.begin(), choices.end(), cheaper);
      for (size_t k = 0; k < std::min<size_t>(3, choices.size()); ++k) {
        for (float lead : {.25f, .5f, .75f}) {
          for (int early : {0, 1}) {
            auto b = choices[k];
            b.second = b.mid;
            for (const auto &axis : axes) {
              const auto x = axis[early], y = axis[1 - early];
              b.mid[y] += lead * (start[y] - b.mid[y]);
              b.second[x] += lead * (ends[b.index][x] - b.second[x]);
            }
            clear.push_back(std::move(b));
          }
        }
      }
    }
    if (clear.size() > 16)
      clear.resize(16);
    return clear;
  }
  // After the midpoint search misses, move the bend along the chord.
  // Keep distinct seeds per IK branch and halve the joint step on each pass.
  if (pass_kind == BendPass::Adaptive) {
    std::vector<Bend> bases;
    for (size_t i = 0; i < ends.size(); ++i)
      for (float t : {.25f, .375f, .5f, .625f, .75f}) {
        auto q = start;
        for (size_t j = 0; j < dof; ++j) q[j] += t * (ends[i][j] - start[j]);
        bases.push_back({i, std::move(q), 0.});
      }
    const auto cheaper = [](const Bend &a, const Bend &b) { return a.cost < b.cost; };
    for (int pass = 0; pass < 4 && !bases.empty() && clear.size() < 12; ++pass) {
      std::vector<Bend> probes, reused;
      const float step = .25f / (1 << pass);
      for (const auto &base : bases) {
        for (const auto &axis : axes) {
          for (float k : {-3.f, -2.5f, -2.f, -1.5f, 1.5f, 2.f, 2.5f, 3.f}) {
            auto b = base;
            for (size_t j : axis)
              b.mid[j] = std::clamp(b.mid[j] + step * k * std::copysign(1.f, ends[b.index][j] - start[j]),
                                    lower[j], upper[j]);
            if (!pass && history) {
              const auto found = history->counts.find({b.index, b.mid});
              if (found != history->counts.end()) {
                b.cost = cost(b.mid, ends[b.index]) + 10 * found->second;
                if (!found->second)
                  clear.push_back(b);
                reused.push_back(std::move(b));
                continue;
              }
            }
            probes.push_back(std::move(b));
          }
        }
      }
      for (size_t i = 0; i < probes.size(); i += batch) {
        const size_t count = std::min(batch, probes.size() - i);
        const auto flags = screen(probes, i, steps);
        for (size_t r = 0; r < count; ++r) {
          auto &b = probes[i+r];
          const auto first = flags.begin() + r * steps;
          const auto hits = std::count_if(first, first + steps, [](auto v) { return v != 0; });
          b.cost = cost(b.mid, ends[b.index]) + 10 * hits;
          if (!hits) clear.push_back(b);
        }
      }
      probes.insert(probes.end(),reused.begin(),reused.end());
      std::stable_sort(probes.begin(), probes.end(), cheaper);
      bases.clear();
      std::vector<int> kept(ends.size());
      for (auto &b : probes) {
        if (kept[b.index] >= 3) continue;
        if (std::any_of(bases.begin(), bases.end(), [&](const Bend &x) {
              if (x.index != b.index) return false;
              for (size_t j = 0; j < dof; ++j)
                if (std::abs(x.mid[j] - b.mid[j]) > step) return false;
              return true;
            })) continue;
        ++kept[b.index];
        bases.push_back(std::move(b));
      }
    }
    std::stable_sort(clear.begin(), clear.end(), cheaper);
    if (clear.size() > 16) clear.resize(16);
    return clear;
  }
  for (size_t k = 1; k <= steps; ++k)
    for (size_t j = 0; j < dof; ++j)
      rows[(k - 1) * dof + j] = start[j] + (ends.front()[j] - start[j]) * float(k) / (steps + 1);
  const auto chord = check(rows.data(), steps);
  if (std::none_of(chord.begin(), chord.end(), [](auto v) { return v != 0; })) {
    clear.push_back({0, {}, 0.});
    if (ends.size() > 1) return clear;
  }
  constexpr float outer = .8F, inner = .65F;
  for (size_t i = 0; i < ends.size(); ++i) {
    const auto &q = ends[i];
    for (const auto &axis : axes) {
      for (float offset : {-outer, -inner, -.5F, -.25F, .25F, .5F, inner, outer}) {
        if (dof != 7 && std::abs(offset) == inner) continue;
        std::vector<float> mid(dof);
        for (size_t j = 0; j < dof; ++j)
          mid[j] = .5F * (start[j] + q[j]);
        for (size_t j : axis)
          mid[j] += std::copysign(1.F, q[j] - start[j]) * offset;
        const auto score = cost(mid, q);
        choices.push_back({i, std::move(mid), score});
      }
    }
  }
  std::stable_sort(choices.begin(), choices.end(),
                   [](const Bend &a, const Bend &b) { return a.cost < b.cost; });
  std::vector<Bend> frontier;
  std::vector<size_t> nearest(ends.size(), choices.size()), hits(ends.size(), steps);
  bool interior_clear = false;
  // Every 3rd sample of a 47-point screen is exactly the 15-point grid.
  // Reject occupied chords early, then resolve survivors at the original density.
  // A short precontact probe needs the original ranking of near misses:
  // a different elbow branch can invalidate the reverse approach after release.
  const size_t coarse = refine && !c2_only && dof == 7 ? 15 : steps;
  for (size_t begin = 0; begin < choices.size(); begin += capacity / coarse) {
    const auto flags = screen(choices, begin, coarse);
    const size_t count = flags.size() / coarse;
    std::vector<Bend> survivors;
    std::vector<size_t> survivor_indices;
    std::vector<size_t> blocked_count(count);
    for (size_t i = 0; i < count; ++i) {
      const auto first = flags.begin() + i * coarse;
      const auto blocked = std::count_if(first, first + coarse, [](auto x) { return x != 0; });
      blocked_count[i] = blocked * ((steps + 1) / (coarse + 1));
      // Preserve the carrying frontier, including grazes with up to two hits.
      if (coarse < steps && blocked <= (carrying ? 2 : 0)) {
        survivors.push_back(choices[begin + i]);
        survivor_indices.push_back(i);
      }
    }
    if (!survivors.empty()) {
      size_t cursor = 0;
      for (size_t j = 0; j < survivors.size(); j += batch) {
        const auto dense = screen(survivors, j, steps);
        for (size_t k = 0; k < dense.size(); k += steps) {
          blocked_count[survivor_indices[cursor++]] =
              std::count_if(dense.begin() + k, dense.begin() + k + steps, [](auto x) { return x != 0; });
        }
      }
    }
    for (size_t i = 0; i < count; ++i) {
      const auto blocked = blocked_count[i];
      const auto &b = choices[begin + i];
      if (history && blocked && b.index < 2) {
        const auto first = flags.begin() + i * coarse;
        size_t lo = 0, hi = coarse - 1;
        while (!first[lo])
          ++lo;
        while (!first[hi])
          --hi;
        history->blocked.push_back(
            {b, int(blocked), float(lo + 1) / (coarse + 1), float(hi + 1) / (coarse + 1)});
        history->counts.emplace(std::make_pair(b.index, b.mid), int(blocked));
      }
      if (refine && blocked && size_t(blocked) < hits[b.index]) {
        nearest[b.index] = begin + i;
        hits[b.index] = blocked;
      }
      if (carrying && dof == 7 && blocked <= 2) {
        bool at_edge = false;
        for (size_t j = 0; j < dof; ++j) {
          const float delta = b.mid[j] - .5F * (start[j] + ends[b.index][j]);
          if (std::abs(delta) > (inner + outer) / 2) {
            at_edge = true;
            if (frontier.size() < ends.size()) frontier.push_back(b);
            break;
          }
        }
        if (!blocked && !at_edge) interior_clear = true;
      }
      if (!blocked) clear.push_back(b);
      if (clear.size() == (dof == 7 ? 24 : 8)) return clear;
    }
  }
  // Refine the least obstructed chord of each branch in one extra GPU batch.
  // Move one column at a time so either arm can also clear an asymmetric obstacle.
  if (refine && clear.empty()) {
    std::vector<Bend> local;
    for (float step : {.125F, .25F, .5F}) {
      for (size_t j = 0; j < dof; ++j) {
        for (auto index : nearest) {
          if (index == choices.size()) continue;
          for (float direction : {-step, step}) {
            if (local.size() == capacity / coarse) break;
            auto probe = choices[index];
            probe.mid[j] += direction;
            local.push_back(std::move(probe));
          }
        }
      }
    }
    if (!local.empty()) {
      if (coarse < steps) {
        const auto flags = screen(local, 0, coarse);
        std::vector<Bend> free;
        for (size_t i = 0; i < local.size(); ++i) {
          const auto first = flags.begin() + i * coarse;
          if (std::none_of(first, first + coarse, [](auto x) { return x != 0; }))
            free.push_back(std::move(local[i]));
        }
        local = std::move(free);
      }
      for (size_t j = 0; j < local.size() && clear.size() < 8; j += batch) {
        const auto flags = screen(local, j, steps);
        for (size_t i = 0; i < flags.size() / steps && clear.size() < 8; ++i) {
          const auto first = flags.begin() + i * steps;
          if (std::none_of(first, first + steps, [](auto x) { return x != 0; }))
            clear.push_back(std::move(local[j + i]));
        }
      }
    }
  }
  // If only the outermost bends survive, look for a band of feasible
  // bends instead of accepting a single path on the collision boundary.
  if (frontier.empty() || interior_clear) return clear;
  std::vector<Bend> probes;
  for (const auto &b : frontier) {
    for (float fraction : {.25F, .5F, .75F}) {
      auto next = b;
      for (size_t j = 0; j < dof; ++j) {
        const float centre = .5F * (start[j] + ends[b.index][j]);
        next.mid[j] += (b.mid[j] - centre) * (fraction * (outer - inner) / outer);
      }
      probes.push_back(std::move(next));
    }
  }
  if (probes.size() > batch) return clear;
  const auto flags = screen(probes, 0, steps);
  std::vector<Bend> expanded;
  for (size_t i = 0; i < probes.size(); i += 3) {
    const auto free = [&](size_t j) {
      const auto first = flags.begin() + j * steps;
      return std::none_of(first, first + steps, [](auto x) { return x != 0; });
    };
    if (free(i+1) && (free(i) || free(i+2)))
      expanded.push_back(probes[i + 1]);
  }
  clear.insert(clear.begin(), expanded.begin(), expanded.end());
  return clear;
}

// Nudge the internal knot toward the interpolated tool axis. A projection
// is an initial guess only, never a substitute for trajectory validation.
inline void project_axis(const RobotModel &robot, JointMap state, const std::vector<std::string> &names,
                         const std::string &arm, const std::vector<float> &start,
                         const std::vector<float> &end, std::vector<float> &mid) {
  auto axis = [&](const std::vector<float> &q) -> Eigen::Vector3d {
    for (size_t j = 0; j < q.size(); ++j)
      state[names[j]] = q[j];
    return robot.tool(state, arm).linear().col(2);
  };
  const Eigen::Vector3d axis_sum = axis(start) + axis(end);
  if (axis_sum.norm() < 1e-6) return;
  const Eigen::Vector3d goal = axis_sum.normalized();
  auto center = axis(mid);
  Eigen::Matrix<double, 3, 7> J;
  for (size_t j = 0; j < 7; ++j) {
    auto offset = mid;
    offset[j] += .001F;
    J.col(j) = (axis(offset) - center) / .001;
  }
  const Eigen::Matrix3d H = J * J.transpose() + .05 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix<double, 7, 1> change = J.transpose() * H.ldlt().solve(goal - center);
  for (size_t j = 0; j < 7; ++j)
    mid[j] += change[j];
}

inline bool check_bend_pose(const RobotModel &robot, JointMap state, const Trajectory &path,
                            const std::vector<std::string> &tools, const std::vector<float> &p,
                            const std::vector<float> &q, const PlannerSettings &settings) {
  const auto frames = [&](const auto &point) {
    for (size_t j = 0; j < path.joint_names.size(); ++j)
      state[path.joint_names[j]] = point.positions[j];
    return robot.forward(state);
  };
  const auto from = frames(path.points.front()), to = frames(path.points.back());
  std::vector<std::string> arms;
  std::vector<double> signs, bounds;
  for (size_t i = 0; i < tools.size(); ++i) {
    const auto &lookup = robot.profile.tools;
    const auto it =
        std::find_if(lookup.begin(), lookup.end(), [&](const auto &kv) { return kv.second == tools[i]; });
    if (it == lookup.end()) return false;
    arms.push_back(it->first);
    const auto &end = to.at(tools[i]);
    const Eigen::Vector3d xyz(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
    const Eigen::Quaterniond rot(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
    if ((end.translation() - xyz).norm() > settings.position_tolerance ||
        rot.angularDistance(Eigen::Quaterniond(end.linear())) > settings.orientation_tolerance)
      return false;
    const double sign = std::copysign(1., end.linear()(2, 2));
    const double worst = std::min(sign * from.at(tools[i]).linear()(2, 2), sign * end.linear()(2, 2));
    signs.push_back(sign);
    bounds.push_back(
        std::cos(std::min(M_PI, std::acos(std::clamp(worst, -1., 1.)) + settings.orientation_tolerance)));
  }
  const auto level = [&](size_t k) {
    for (size_t j = 0; j < path.joint_names.size(); ++j)
      state[path.joint_names[j]] = path.points[k].positions[j];
    for (size_t j = 0; j < tools.size(); ++j)
      if (signs[j] * robot.tool(state, arms[j]).linear()(2, 2) < bounds[j]) return false;
    return true;
  };
  const auto middle = path.points.size() / 2;
  if (!level(middle)) return false;
  for (size_t k = 1; k + 1 < path.points.size(); ++k)
    if (k != middle && !level(k)) return false;
  return true;
}
} // namespace curobo_ros_cpp::detail
