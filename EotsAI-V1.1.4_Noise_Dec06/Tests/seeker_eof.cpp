// Reader lifecycle test: no GUI or network output; use a local video fixture.
// Link with Src/Seeker.cpp and the OpenCV/FFmpeg libraries from the makefile.
#include "Seeker.h"
#include <cassert>
bool SingleVideo = true, IRVideoReadFlag = true, EOVideoReadFlag = true;
UInt8_t AI_Type = 4;
UInt16_t FrameDelay = 0;
std::string EO_VideoSrc, IR_VideoSrc;
struct _VideoData_ CameraData;
pthread_mutex_t CameraDataMutex = PTHREAD_MUTEX_INITIALIZER;
static volatile sig_atomic_t StopSignals = 0;
static void onStop(int) { ++StopSignals; }
int main(int argc, char **argv)
{
    assert(argc == 2);
    EO_VideoSrc = IR_VideoSrc = argv[1];
    signal(SIGINT, onStop);
    for (UInt8_t mode : {4, 3})
    {
        AI_Type = mode;
        IRVideoReadFlag = EOVideoReadFlag = true;
        CameraData.FrameFlag = false;
        {
            Seeker seeker;
            pthread_t reader;
            assert(pthread_create(&reader, nullptr, mode == 4 ? Seeker::readEOFramesThread : Seeker::readIRFramesThread, &seeker) == 0);
            assert(pthread_join(reader, nullptr) == 0);
        }
    }
    assert(StopSignals == 2); // exactly one EOF notification per reader
    std::cerr << "PASS: EO and IR readers return at EOF and release only initialized streams.\n";
}
