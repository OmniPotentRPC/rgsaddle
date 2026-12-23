/* rgsaddle::DescriptorBand from a framed DescriptorPlanConfig. The argument
 * names a file with the plan of rgsaddle::descriptor_spec(), written by
 * tests/cxx_abi.rs. Both constructors have to give the same band. */
#include "hcn_model.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: descriptor_band_message PLAN\n");
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary);
    const std::vector<char> text((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
    const std::vector<std::uint8_t> plan(text.begin(), text.end());

    const auto start = hcn::start_band();
    const auto settings = hcn::config();
    rgsaddle::DescriptorBand from_plan(settings, plan.data(), plan.size(), hcn::n_images,
                                       hcn::n_atoms, start.data(), hcn::elements);
    rgsaddle::DescriptorBand from_spec(settings, rgsaddle::descriptor_spec(), hcn::n_images,
                                       hcn::n_atoms, start.data(), hcn::elements);
    const auto report = hcn::run(from_plan);
    const auto expected = hcn::run(from_spec);
    if (!report.converged || report.steps != expected.steps) {
        std::fprintf(stderr, "steps %lld from the plan, %lld from the specification\n",
                     static_cast<long long>(report.steps), static_cast<long long>(expected.steps));
        return 1;
    }
    if (from_plan.positions() != from_spec.positions() ||
        from_plan.energies() != from_spec.energies()) {
        std::fprintf(stderr, "the plan and the specification give different bands\n");
        return 1;
    }

    const std::uint8_t no_plan[4] = {1, 2, 3, 4};
    try {
        rgsaddle::DescriptorBand refused(settings, no_plan, sizeof no_plan, hcn::n_images,
                                         hcn::n_atoms, start.data(), hcn::elements);
        std::fprintf(stderr, "four bytes were taken for a plan\n");
        return 1;
    } catch (std::runtime_error const&) {
    }

    std::printf("RGSADDLE_DESCRIPTOR_BAND_MESSAGE_OK\n");
    return 0;
}
