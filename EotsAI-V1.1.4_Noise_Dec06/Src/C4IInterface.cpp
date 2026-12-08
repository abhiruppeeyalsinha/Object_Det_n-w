// ============================================================================
// Name        : C4IInterface.cpp
// ============================================================================


// ---------- Header Inclusion ----------
#include "C4IInterface.h"


// Constructor
C4IInterface::C4IInterface(void)
{
    Len = sizeof(CAddr);

    RecvSock = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0);
    SendSock = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0);

    memset(&SAddr, 0, sizeof(SAddr));
    memset(&CAddr, 0, sizeof(CAddr));
    memset(&RAddr, 0, sizeof(RAddr));

    SAddr.sin_family = AF_INET;
    SAddr.sin_addr.s_addr = INADDR_ANY;
    SAddr.sin_port = htons(AI_Port);

    CAddr.sin_family = AF_INET;
    CAddr.sin_addr.s_addr = inet_addr(C4I_IPAddr.c_str());
    CAddr.sin_port = htons(C4I_Port);

    // Release UDP Port if already bound
    releaseUDPPort(AI_Port);

    if (bind(RecvSock, (struct sockaddr*)&SAddr, sizeof(SAddr)) < 0)
    {
        perror((string("Bind : ") + to_string(AI_Port) + string(" : ")).c_str());
        raise(SIGINT);
    }

    return;
}


// Destructor
C4IInterface :: ~C4IInterface(void)
{
    close(SendSock);
    close(RecvSock);

    return;
}


// Receive Cmd Function
void C4IInterface::recvCmdC4I(void)
{
    Int32_t RetVal = 0, ByteCnt = 0;

    struct timespec ts;
    ts.tv_sec = 0;				// seconds
    ts.tv_nsec = 1000 * 10;		// 10 microseconds

    while (C4ICmdRecvFlag == true)
    {
        clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr);
        memset(AICmd.Buffer, 0, sizeof(AICmd.Buffer));

        try
        {
            RetVal = recvfrom(RecvSock, AICmd.Buffer, sizeof(AICmd.AICmdStruct), MSG_DONTWAIT, (struct sockaddr*)&RAddr, &Len);
            if (RetVal <= 0)
            {
                continue;
            }
        }
        catch (exception& e)
        {
            cerr << "Error : Receive failed C4I command : " << e.what() << endl;
            continue;
        }


        AIResp.AIRespStruct.Header[0] = AI_ID;
        AIResp.AIRespStruct.Header[1] = C4I_ID;
        AIResp.AIRespStruct.Header[2] = AICmd.Buffer[2];
        AIResp.AIRespStruct.DataLen = 0x01U;
        AIResp.AIRespStruct.CheckSum = 0x00U;


        // Check Headers
        if (AICmd.Buffer[0] != C4I_ID || AICmd.Buffer[1] != AI_ID)
        {
            AIResp.AIRespStruct.AckByte = 0xB2U;
            goto SEND;
        }

        // Check CheckSum


        cout << "Recv Data from C4I : L - " << RetVal << " : ";
        for (ByteCnt = 0; ByteCnt < RetVal; ByteCnt++)
        {
            printf("%02X ", TgtData.Buffer[ByteCnt]);
        }
        cout << endl;


        // Change AI Type According C4I
        if (AICmd.Buffer[2] == AISwitchCmd)
        {
            if (AICmd.AICmdStruct.AIType == 1U)
            {
                AI_Type = 1;
                cout << "IR AI cmd recv from C4I..." << endl;
            }
            else if (AICmd.AICmdStruct.AIType == 2U)
            {
                AI_Type = 2;
                cout << "EO AI cmd recv from C4I..." << endl;
            }
            else if (AICmd.AICmdStruct.AIType == 3U)
            {
                AI_Type = 3;
                cout << "IR Classical 1 cmd recv from C4I..." << endl;
            }
            else if (AICmd.AICmdStruct.AIType == 4U)
            {
                AI_Type = 4;
                cout << "EO Classical 1 cmd recv from C4I..." << endl;
            }
            else if (AICmd.AICmdStruct.AIType == 5U)
            {
                AI_Type = 5;
                cout << "IR Classical 2 cmd recv from C4I..." << endl;
            }
            else if (AICmd.AICmdStruct.AIType == 6U)
            {
                AI_Type = 6;
                cout << "EO Classical 2 cmd recv from C4I..." << endl;
            }
            else
            {
                AI_Type = 0;
                cout << "AI off cmd recv from C4I..." << endl;
            }

            TargetLimit = AICmd.AICmdStruct.TargetLimit;
            if (TargetLimit > 5000U)
            {
                TargetLimit = 5000U;
            }

            AIResp.AIRespStruct.AckByte = 0xE5U;
        }

        else if (AICmd.Buffer[2] == SaveVideoCmd)
        {
            SaveVideo = !!AICmd.SaveCmdStruct.Stat;
            AIResp.AIRespStruct.AckByte = 0xE5U;
        }

        else
        {
            AIResp.AIRespStruct.AckByte = 0xB2U;
        }

    SEND:
        try
        {
            RetVal = AIResp.AIRespStruct.DataLen + 0x05U;
            RetVal = sendto(RecvSock, AIResp.Buffer, RetVal, 0, (struct sockaddr*)&CAddr, sizeof(CAddr));
            cout << "Sent Response to C4I : L:" << RetVal << " : ";
            for (ByteCnt = 0; ByteCnt < RetVal; ByteCnt++)
            {
                printf("%02X ", AIResp.Buffer[ByteCnt]);
            }
            cout << endl;
        }
        catch (exception& e)
        {
            cerr << "Error : " << e.what() << endl;
        }
    }

    return;
}


// ============================================================================
// Send Data Function
// ============================================================================
void C4IInterface::sendDataC4I(void)
{
    UInt32_t FrameLength;
    UInt8_t Packet[64 * 1024];
    vector<UInt8_t> FrameBuff;

    Int32_t RetVal = 0;
    UInt64_t FrameCnt = 0;
    UInt8_t PacketCnt = 0, PacketNo = 0;
    UInt16_t BuffSize = 63 * 1024, PacketSize = 0;

    string Time;
    Size VideoDim;
    stringstream ss;
    UInt16_t SaveFrameCnt = 0;

    VideoWriter IR_OutVid, EO_OutVid;

    Mat StreamFrame;
    bool HasC4IFrame = false;
    struct _VideoData_ LocalVideoData;

    steady_clock::time_point SaveTime = steady_clock::now();

    auto now = system_clock::now();
    auto in_time_t = system_clock::to_time_t(now);

    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 1000 * 10;     // 10 microseconds


    while (C4IDataSendFlag == true)
    {
        clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr);


        // --------------------------------------------------------------------
        // --------------------------------------------------------------------
        // Atomically consume current C4I frame
        // --------------------------------------------------------------------
        HasC4IFrame = false;

        pthread_mutex_lock(&C4IVideoDataMutex);

        if (C4IVideoData.FrameFlag == true)
        {
            LocalVideoData.VideoFrame = C4IVideoData.VideoFrame.clone();
            LocalVideoData.VideoType = C4IVideoData.VideoType;
            LocalVideoData.FrameTime = C4IVideoData.FrameTime;

            C4IVideoData.FrameFlag = false;
            HasC4IFrame = true;
        }

        pthread_mutex_unlock(&C4IVideoDataMutex);

        if (HasC4IFrame == false)
        {
            if (duration_cast<seconds>(
                steady_clock::now() - SaveTime).count() > 5 * 60)
            {
                if (IR_OutVid.isOpened())
                {
                    IR_OutVid.release();
                }

                if (EO_OutVid.isOpened())
                {
                    EO_OutVid.release();
                }

                SaveTime = steady_clock::now();
            }

            usleep(1000 * 2);
            continue;
        }

        // --------------------------------------------------------------------
        // Basic Frame Validation
        // --------------------------------------------------------------------
        if (LocalVideoData.VideoFrame.empty())
        {
            cerr << "C4I ERROR : Empty VideoFrame received"
                << endl
                << flush;

            continue;
        }


        // --------------------------------------------------------------------
        // Send Target Data to C4I/
        // --------------------------------------------------------------------
        try
        {
            RetVal = TgtData.TgtDataStruct.DataLen + 0x06U;

            RetVal = sendto(
                SendSock,
                TgtData.Buffer,
                RetVal,
                0,
                (struct sockaddr*)&CAddr,
                Len);

            cout << "Sent Target Data to C4I : L:"
                << RetVal
                << endl;
        }
        catch (exception& e)
        {
            cerr << "Error : Target data send failed : "
                << e.what()
                << endl;
        }


        // --------------------------------------------------------------------
        // Save Video
        // --------------------------------------------------------------------
        if (SaveVideo == true || AutoSaveVideo == true)
        {
            SaveTime = steady_clock::now();


            // ----------------------------------------------------------------
            // IR Video
            // VideoType = 1, 3, 5
            // ----------------------------------------------------------------
            if (LocalVideoData.VideoType == 1U || LocalVideoData.VideoType == 3U || LocalVideoData.VideoType == 5U)
            {
                if (SaveFrameCnt >= 7500U && IR_OutVid.isOpened())
                {
                    IR_OutVid.release();
                    SaveFrameCnt = 0U;
                }


                if (!IR_OutVid.isOpened())
                {
                    VideoDim.width = LocalVideoData.VideoFrame.cols;
                    VideoDim.height = LocalVideoData.VideoFrame.rows;

                    now = system_clock::now();
                    in_time_t = system_clock::to_time_t(now);

                    ss.str("");
                    ss.clear();

                    ss << put_time(
                        localtime(&in_time_t),
                        "%d-%m-%y_%H:%M:%S");

                    Time = ss.str();


                    // --------------------------------------------------------
                    // Determine whether source is color or grayscale
                    // --------------------------------------------------------
                    bool IsColorFrame =
                        (LocalVideoData.VideoFrame.channels() != 1);


                    IR_OutVid.open(SavePath + "IR_" + Time + ".avi", VideoWriter::fourcc('X', 'V', 'I', 'D'), VideoFPS, VideoDim, IsColorFrame);


                    if (EO_OutVid.isOpened())
                    {
                        EO_OutVid.release();
                        SaveFrameCnt = 0U;
                    }
                }


                if (IR_OutVid.isOpened())
                {
                    try
                    {
                        IR_OutVid.write(LocalVideoData.VideoFrame);
                        SaveFrameCnt++;
                    }
                    catch (const cv::Exception& e)
                    {
                        cerr << "C4I IR VideoWriter OpenCV Error : "
                            << e.what()
                            << endl
                            << flush;

                        IR_OutVid.release();
                    }
                }
            }


            // ----------------------------------------------------------------
            // EO Video
            // VideoType = 2, 4, 6
            // ----------------------------------------------------------------
            else if (LocalVideoData.VideoType == 2U || LocalVideoData.VideoType == 4U || LocalVideoData.VideoType == 6U)
            {
                if (SaveFrameCnt >= 7500U && EO_OutVid.isOpened())
                {
                    EO_OutVid.release();
                    SaveFrameCnt = 0U;
                }


                if (!EO_OutVid.isOpened())
                {
                    VideoDim.width = LocalVideoData.VideoFrame.cols;
                    VideoDim.height = LocalVideoData.VideoFrame.rows;

                    now = system_clock::now();
                    in_time_t = system_clock::to_time_t(now);

                    ss.str("");
                    ss.clear();

                    ss << put_time(localtime(&in_time_t), "%d-%m-%y_%H:%M:%S");

                    Time = ss.str();


                    bool IsColorFrame = (LocalVideoData.VideoFrame.channels() != 1);


                    EO_OutVid.open(SavePath + "EO_" + Time + ".avi", VideoWriter::fourcc('X', 'V', 'I', 'D'), VideoFPS, VideoDim, IsColorFrame);


                    if (IR_OutVid.isOpened())
                    {
                        IR_OutVid.release();
                        SaveFrameCnt = 0U;
                    }
                }


                if (EO_OutVid.isOpened())
                {
                    try
                    {
                        EO_OutVid.write(LocalVideoData.VideoFrame);
                        SaveFrameCnt++;
                    }
                    catch (const cv::Exception& e)
                    {
                        cerr << "C4I EO VideoWriter OpenCV Error : "
                            << e.what()
                            << endl
                            << flush;

                        EO_OutVid.release();
                    }
                }
            }
        }


        // ====================================================================
        // DISPLAY & VIDEO STREAM CONFIGURATION
        // ====================================================================

        try
        {
         
            LocalVideoData.VideoFrame.copyTo(StreamFrame);


            if (StreamFrame.empty())
            {
                cerr << "C4I ERROR : StreamFrame is empty after copy"
                    << endl
                    << flush;

                continue;
            }


            // ----------------------------------------------------------------
            // Resize local streaming frame
            // ----------------------------------------------------------------
            resize(
                StreamFrame,
                StreamFrame,
                Size(640, 512));


            // ----------------------------------------------------------------
            // DEBUG
            // Remove this print after confirming stable operation.
            // ----------------------------------------------------------------
            cout << "[C4I FRAME DEBUG]"
                << " VideoType="
                << (UInt32_t)LocalVideoData.VideoType
                << " Channels="
                << StreamFrame.channels()
                << " Type="
                << StreamFrame.type()
                << " Size="
                << StreamFrame.cols
                << "x"
                << StreamFrame.rows
                << endl
                << flush;


            // ----------------------------------------------------------------
            // IR VIDEO
            //
            // VideoType:
            //      1 = IR AI
            //      3 = IR Classical 1
            //      5 = IR Classical 2
            //
            // Streaming requirement: grayscale
            // ----------------------------------------------------------------
            if (LocalVideoData.VideoType == 1U ||
                LocalVideoData.VideoType == 3U ||
                LocalVideoData.VideoType == 5U)
            {
                // ------------------------------------------------------------
                // Already grayscale
                // ------------------------------------------------------------
                if (StreamFrame.channels() == 1)
                {
                    // Nothing to do.
                }

                // ------------------------------------------------------------
                // BGR -> GRAY
                // ------------------------------------------------------------
                else if (StreamFrame.channels() == 3)
                {
                    cvtColor(
                        StreamFrame,
                        StreamFrame,
                        COLOR_BGR2GRAY);
                }

                // ------------------------------------------------------------
                // BGRA -> GRAY
                // ------------------------------------------------------------
                else if (StreamFrame.channels() == 4)
                {
                    cvtColor(
                        StreamFrame,
                        StreamFrame,
                        COLOR_BGRA2GRAY);
                }

                // ------------------------------------------------------------
                // Invalid / unsupported input
                // ------------------------------------------------------------
                else
                {
                    cerr << "C4I ERROR : Unsupported IR frame channels = "
                        << StreamFrame.channels()
                        << " Type = "
                        << StreamFrame.type()
                        << " Size = "
                        << StreamFrame.cols
                        << "x"
                        << StreamFrame.rows
                        << endl
                        << flush;

                    continue;
                }
            }


            // ----------------------------------------------------------------
            // EO VIDEO
            //
            // VideoType:
            //      2 = EO AI
            //      4 = EO Classical 1
            //      6 = EO Classical 2
            //
            // EO should normally stay BGR.
            // ----------------------------------------------------------------
            else if (LocalVideoData.VideoType == 2U ||
                LocalVideoData.VideoType == 4U ||
                LocalVideoData.VideoType == 6U)
            {
                // ------------------------------------------------------------
                // EO frame is already BGR
                // ------------------------------------------------------------
                if (StreamFrame.channels() == 3)
                {
                    // Nothing to do.
                }

                // ------------------------------------------------------------
                // Grayscale EO -> BGR
                //
                // This is defensive protection. Normally EO should arrive BGR.
                // ------------------------------------------------------------
                else if (StreamFrame.channels() == 1)
                {
                    cvtColor(
                        StreamFrame,
                        StreamFrame,
                        COLOR_GRAY2BGR);
                }

                // ------------------------------------------------------------
                // BGRA -> BGR
                // ------------------------------------------------------------
                else if (StreamFrame.channels() == 4)
                {
                    cvtColor(
                        StreamFrame,
                        StreamFrame,
                        COLOR_BGRA2BGR);
                }

                else
                {
                    cerr << "C4I ERROR : Unsupported EO frame channels = " << StreamFrame.channels()
                        << " Type = " << StreamFrame.type()
                        << " Size = " << StreamFrame.cols << "x"
                        << StreamFrame.rows << endl << flush;

                    continue;
                }
            }
            else
            {
                cerr << "C4I WARNING : Unknown VideoType = "
                    << (UInt32_t)LocalVideoData.VideoType
                    << endl
                    << flush;
            }


            // ----------------------------------------------------------------
            // Display Video Frame
            // ----------------------------------------------------------------
            if (DisplayFrame == true)
            {
                namedWindow("EOTS AI Video", WINDOW_NORMAL);
                imshow("EOTS AI Video", StreamFrame);

                if (waitKey(1) == 'q')
                {
                    ProcessVideoFlag = false;
                    break;
                }
            }


            // ----------------------------------------------------------------
            // JPEG Encode Local Frame
            // ----------------------------------------------------------------
            FrameBuff.clear();

            bool EncodeStatus = imencode(".jpeg", StreamFrame, FrameBuff, { IMWRITE_JPEG_QUALITY, 60 });


            if (EncodeStatus == false || FrameBuff.empty())
            {
                cerr << "C4I ERROR : JPEG encoding failed" << endl << flush;

                continue;
            }


            FrameLength = static_cast<UInt32_t>(FrameBuff.size());
        }
        catch (const cv::Exception& e)
        {
            // ----------------------------------------------------------------
            // Important:
            // A bad frame should not terminate the complete EOTS application.
            // ----------------------------------------------------------------
            cerr << "C4I OpenCV ERROR : "
                << e.what()
                << endl
                << flush;

            continue;
        }
        catch (const exception& e)
        {
            cerr << "C4I Stream ERROR : "
                << e.what()
                << endl
                << flush;

            continue;
        }


        // ====================================================================
        // PACKET CONFIGURATION
        // ====================================================================

        PacketCnt =
            1U +
            (UInt8_t)(BuffSize < FrameLength);


        if (FrameLength > (UInt32_t)(BuffSize * 2U))
        {
            cout << "Video Packet Size is too big..."
                << endl;

            continue;
        }


        // ====================================================================
        // SEND VIDEO PACKETS
        // ====================================================================

        for (PacketNo = 0;
            PacketNo < PacketCnt;
            PacketNo++)
        {
            PacketSize =
                FindMin(
                    BuffSize,
                    (FrameLength - (PacketNo * BuffSize)))
                + 7U;


            Packet[0] = (UInt8_t)AI_ID;
            Packet[1] = (UInt8_t)C4I_ID;
            Packet[2] = (UInt8_t)VideoDataCmd;
            Packet[3] = (UInt8_t)((PacketSize >> 0U) & 0xFFU);
            Packet[4] = (UInt8_t)((PacketSize >> 8U) & 0xFFU);
            Packet[5] = (UInt8_t)LocalVideoData.VideoType;


            memcpy((void*)(Packet + 6U), (void*)&FrameCnt, 4U);


            Packet[10] = (UInt8_t)PacketCnt;
            Packet[11] = (UInt8_t)PacketNo;


            memcpy((Packet + 12U), FrameBuff.data() + (PacketNo * BuffSize), (PacketSize - 7U));
            Packet[PacketSize + 5U] = (UInt8_t)0x00U;


            // ----------------------------------------------------------------
            // Send Packet
            // ----------------------------------------------------------------
            try
            {
                usleep(1000 * 4);

                RetVal = sendto(SendSock, Packet, (PacketSize + 13), 0, (struct sockaddr*)&CAddr, Len);


                cout << "Sent Video Data to C4I : L:"
                    << RetVal
                    << " F:"
                    << FrameCnt
                    << " PC:"
                    << (UInt32_t)PacketCnt
                    << " PN:"
                    << (UInt32_t)(PacketNo + 1U)
                    << endl;
            }
            catch (exception& e)
            {
                cerr << "Error : Video packet send failed : "
                    << e.what()
                    << endl;

                continue;
            }
        }


        cout << endl;

        FrameCnt++;
    }


    // ========================================================================
    // Cleanup
    // ========================================================================

    if (IR_OutVid.isOpened())
    {
        IR_OutVid.release();
    }


    if (EO_OutVid.isOpened())
    {
        EO_OutVid.release();
    }


    return;
}

// Receive Cmd Function
void* C4IInterface::recvCmdC4IThread(void* args)
{
    // Enable deferred cancellation and set type to deferred
    pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, nullptr);
    pthread_setcanceltype(PTHREAD_CANCEL_DEFERRED, nullptr);

    C4IInterface* Instance = static_cast<C4IInterface*>(args);

    Instance->recvCmdC4I();

    pthread_exit(NULL);
    return nullptr;
}


// Send Data Function
void* C4IInterface::sendDataC4IThread(void* args)
{
    // Enable deferred cancellation and set type to deferred
    pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, nullptr);
    pthread_setcanceltype(PTHREAD_CANCEL_DEFERRED, nullptr);

    C4IInterface* Instance = static_cast<C4IInterface*>(args);

    Instance->sendDataC4I();

    pthread_exit(NULL);
    return nullptr;
}




