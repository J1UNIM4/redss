#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "calculator.hpp"

namespace py = pybind11;

PYBIND11_MODULE(calculator, m) {
    m.doc() = "C++ math and high-precision FedAvg weight aggregator";
    m.def("average_cubes", &average_cubes, py::arg("cubes"),
          "Computes element-wise FedAvg across a list of flattened weight cubes");
}