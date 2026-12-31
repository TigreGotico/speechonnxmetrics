// Runs the C++ core of google/visqol on signal pairs, for generate_visqol_fixture.py.
//
// It makes the calls of VisqolManager::Run on an unmodified checkout at commit
// a1598b143e73441b19d7ca054f55cd8f920565bf. The manager itself needs a TensorFlow Lite
// build, so the generator evaluates the lattice model with the ai-edge-litert package.
//
// Build: get the versions of Armadillo, libsvm and PFFFT that the WORKSPACE file of the
// checkout names, and compile this file, svm.cpp, pffft.c, pffft_common.c and these files
// of src/ with -DARMA_DONT_USE_WRAPPER -DARMA_DONT_USE_BLAS -DARMA_DONT_USE_LAPACK
// -DPFFFT_STATIC_DEFINE and the Abseil libraries: all of src/*.cc, without main.cc,
// commandline_parser.cc, tflite_quality_mapper.cc, visqol_api.cc and visqol_manager.cc.
//
// Usage: visqol_reference <libsvm_nu_svr_model.txt>. Each line of stdin is
// "<speech|audio> <sample rate> <reference> <degraded>" with files of raw float64
// samples. Each line of stdout is a JSON object.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "alignment.h"
#include "gammatone_filterbank.h"
#include "gammatone_spectrogram_builder.h"
#include "neurogram_similiarity_index_measure.h"
#include "speech_similarity_to_quality_mapper.h"
#include "svr_similarity_to_quality_mapper.h"
#include "vad_patch_creator.h"
#include "visqol.h"
using namespace Visqol;

static AudioSignal Load(const std::string& path, size_t sr) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  std::vector<double> x(f.tellg() / sizeof(double));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(x.data()), x.size() * sizeof(double));
  return AudioSignal{AMatrix<double>(x), sr};
}
static void Print(const char* name, const std::vector<double>& v) {
  printf("\"%s\": [", name);
  for (size_t i = 0; i < v.size(); i++) printf("%s%.17g", i ? ", " : "", v[i]);
  printf("], ");
}
int main(int argc, char** argv) {
  std::string mode, ref_path, deg_path;
  size_t sr = 0;
  while (std::cin >> mode >> sr >> ref_path >> deg_path) {
    const bool speech = mode == "speech";
    const AudioSignal ref = Load(ref_path, sr);
    AudioSignal deg = Load(deg_path, sr);
    auto aligned = Alignment::GloballyAlign(ref, deg);
    deg = std::get<0>(aligned);
    std::unique_ptr<ImagePatchCreator> creator;
    std::unique_ptr<SimilarityToQualityMapper> mapper;
    if (speech) {
      creator = std::make_unique<VadPatchCreator>(20);
      mapper = std::make_unique<SpeechSimilarityToQualityMapper>(true);
    } else {
      creator = std::make_unique<ImagePatchCreator>(30);
      mapper = std::make_unique<SvrSimilarityToQualityMapper>(FilePath(argv[1]));
    }
    if (!mapper->Init().ok()) return 1;
    GammatoneSpectrogramBuilder builder(
        GammatoneFilterBank{size_t(speech ? 21 : 32), 50.0}, speech);
    ComparisonPatchesSelector selector(
        std::make_unique<NeurogramSimiliarityIndexMeasure>());
    const AnalysisWindow window{ref.sample_rate, 0.25};
    auto r = Visqol::Visqol().CalculateSimilarity(
        ref, deg, &builder, window, creator.get(), &selector, mapper.get(), 60,
        false);
    if (!r.ok()) {
      printf("{\"error\": \"%s\"}\n", std::string(r.status().message()).c_str());
      fflush(stdout);
      continue;
    }
    printf("{");
    Print("fvnsim", r->fvnsim);
    Print("fvnsim10", r->fvnsim10);
    Print("fstdnsim", r->fstdnsim);
    Print("fvdegenergy", r->fvdegenergy);
    printf("\"vnsim\": %.17g, \"mos\": %.17g}\n", r->vnsim, *r->moslqo);
    fflush(stdout);
  }
}
