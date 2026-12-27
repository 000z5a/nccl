/* SPDX-License-Identifier: Apache-2.0 */
// Compile the real Prometheus writer; the CUDA and inspector state it does not reach here is discarded by the linker.
#include "../inspector_prom.cc"

static void testLog(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}
ncclDebugLogger_t logFn = testLog;
const char* ncclFuncToString(ncclFunc_t) { return "AllReduce"; }
const char* inspectorErrorString(inspectorResult_t) { return "fixture error"; }

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  FILE* file = fopen(argv[1], "w");
  if (!file) return 2;
  inspectorPromDevice device;
  device.nodeName = "node0";
  device.gpuName = "GPU0";
  inspectorPromCollBucketKey coll = {8, 1, ncclFuncAllReduce, 1024, argv[2], "Ring"};
  inspectorPromP2pBucketKey p2p = {8, 1, ncclFuncSend, 1024, argv[2]};
  inspectorPromBucketAgg agg;
  inspectorResult_t ret = inspectorPromWriteCollBucket(file, device, coll, agg);
  if (ret == inspectorSuccess) ret = inspectorPromWriteP2pBucket(file, device, p2p, agg);
  fclose(file);
  return ret == inspectorSuccess ? 0 : 1;
}
