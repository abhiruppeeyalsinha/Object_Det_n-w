// ============================================================================
// Name        : Seeker.h
// ============================================================================


#ifndef SEEKER_H_
#define SEEKER_H_

// ---------- Header Inclusion ----------
#include "Struct.h"
#include "Includes.h"
#include "SysConfig.h"


// ---------- Other Flag Variables ----------
extern bool SingleVideo;

// ---------- Thread Flag Variables ----------
extern bool IRVideoReadFlag;
extern bool EOVideoReadFlag;

// ---------- Config Parameters ----------
extern UInt8_t AI_Type;

// ---------- Camera Variables ----------
extern Size IR_Size;
extern Size EO_Size;
extern UInt16_t VideoFPS;
extern UInt16_t FrameDelay;
extern string IR_VideoSrc;
extern string EO_VideoSrc;

// ---------- Data Path ----------
extern string SavePath;

// ---------- Data Structures & Buffers ----------
extern struct _VideoData_ CameraData;

// ---------- Shared Data Synchronization ----------
extern pthread_mutex_t CameraDataMutex;



// ---------- Class Declaration ----------
class Seeker
{
private:
	// ---------- Private Variables ----------
	// IR Video Stream Variables
	AVFormatContext *IR_pFormatCtx = nullptr;
	AVCodecContext *IR_pCodecCtx = nullptr;

	AVFrame *IR_pFrame = nullptr, *IR_pFrameEO = nullptr;
	AVPacket *IR_packet = nullptr;

	uint8_t *IR_out_buffer = nullptr;
	struct SwsContext *IR_img_convert_ctx = nullptr;

	AVDictionary *IR_avdic = nullptr;
	const AVCodec *IR_pCodec;

	int IR_numBytes, IR_videoStream, IR_y_size, IR_ret;


	// EO Video Stream Variables
	AVFormatContext *EO_pFormatCtx = nullptr;
	AVCodecContext *EO_pCodecCtx = nullptr;

	AVFrame *EO_pFrame = nullptr, *EO_pFrameEO = nullptr;
	AVPacket *EO_packet = nullptr;

	uint8_t *EO_out_buffer = nullptr;
	struct SwsContext *EO_img_convert_ctx = nullptr;

	AVDictionary *EO_avdic = nullptr;
	const AVCodec *EO_pCodec;

	int EO_numBytes, EO_videoStream, EO_y_size, EO_ret;


	// ---------- Private Functions ----------
	// Init IR Video Stream
	bool initIRStream(void);

	// Init EO Video Stream
	bool initEOStream(void);

	// Read IR Video Frames
	void readIRFrames(void);

	// Read EO Video Frames
	void readEOFrames(void);


public:
	// ---------- Public Functions ----------
	// Constructor
	Seeker(void);

	// Destructor
	~Seeker(void);

	// Read IR Video Frames Thread
	static void *readIRFramesThread(void *args);

	// Read EO Video Frames Thread
	static void *readEOFramesThread(void *args);
};


#endif /* SEEKER_H_ */




