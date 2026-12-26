// #include "Inlcudes.hpp"

// using namespace std;
// using namespace cv;

// constexpr uint32_t BUFFER_COUNT = 16;
// volatile std::sig_atomic_t gRunning = 1;

// // ==============================================
// // 1. Signal handler
// // ==============================================

// void SignalHandler(int)
// {
//     gRunning = 0;
// }

// // ==============================================
// // 2. SDK error checking
// // ==============================================

// void CheckResult(
//     const PvResult &result,
//     const char *operation)
// {
//     if (!result.IsOK())
//     {
//         throw runtime_error(string(operation) + ": " + result.GetCodeString().GetAscii() + " - " + result.GetDescription().GetAscii());
//     }
// }

// // ==============================================
// // 3. Discover and select camera
// // ==============================================

// const PvDeviceInfo *SelectDevice(PvSystem &system)
// {
//     cerr << "Searching for cameras..." << endl;

//     CheckResult(system.Find(), "Device discovery");

//     vector<const PvDeviceInfo *> devices;

//     for (uint32_t i = 0;
//          i < system.GetInterfaceCount(); ++i)
//     {
//         const PvInterface *interface =
//             system.GetInterface(i);

//         if (interface == nullptr)
//             continue;

//         for (uint32_t j = 0;
//              j < interface->GetDeviceCount(); ++j)
//         {
//             const PvDeviceInfo *info =
//                 interface->GetDeviceInfo(j);

//             if (info != nullptr)
//             {
//                 devices.push_back(info);

//                 cerr << devices.size() << ". " << info->GetDisplayID().GetAscii() << endl;
//             }
//         }
//     }

//     if (devices.empty())
//     {
//         cerr << "No camera detected." << endl;
//         return nullptr;
//     }

//     size_t selection = 1;

//     if (devices.size() > 1)
//     {
//         cerr << "Select camera number: ";

//         if (!(cin >> selection) ||
//             selection == 0 ||
//             selection > devices.size())
//         {
//             throw runtime_error(
//                 "Invalid camera selection");
//         }
//     }

//     return devices[selection - 1];
// }

// // ==============================================
// // 4. Connect to device
// // ==============================================

// PvDevice *ConnectToDevice(const PvDeviceInfo *deviceInfo)
// {
//     PvResult result;

//     PvDevice *device = PvDevice::CreateAndConnect(deviceInfo, &result);

//     if (!result.IsOK())
//     {
//         if (device != nullptr)
//         {
//             device->Disconnect();
//             PvDevice::Free(device);
//         }

//         CheckResult(result, "Connect  TO Device");
//     }

//     if (device == nullptr)
//         throw runtime_error("Null device pointer");

//     cerr << "Camera connected." << endl;

//     return device;
// }

// // ==============================================
// // 5. Open image stream
// // ==============================================

// PvStream *OpenStream(
//     const PvDeviceInfo *deviceInfo)
// {
//     PvResult result;
//     PvStream *stream = PvStream::CreateAndOpen(deviceInfo, &result);

//     if (!result.IsOK())
//     {
//         if (stream != nullptr)
//         {
//             stream->Close();
//             PvStream::Free(stream);
//         }

//         CheckResult(result, "OpenStream");
//     }

//     if (stream == nullptr)
//         throw runtime_error("Null stream pointer");

//     cerr << "Image stream opened." << endl;

//     return stream;
// }

// // ==============================================
// // 6. Configure stream
// // ==============================================

// void ConfigureStream(PvDevice *device, PvStream *stream)
// {
//     PvDeviceGEV *deviceGEV = dynamic_cast<PvDeviceGEV *>(device);

//     if (deviceGEV != nullptr)
//     {
//         PvStreamGEV *streamGEV = dynamic_cast<PvStreamGEV *>(stream);

//         if (streamGEV == nullptr)
//         {
//             throw runtime_error("Invalid GigE stream");
//         }

//         CheckResult(deviceGEV->NegotiatePacketSize(), "NegotiatePacketSize");
//         CheckResult(deviceGEV->SetStreamDestination(streamGEV->GetLocalIPAddress(), streamGEV->GetLocalPort()), "SetStreamDestination");

//         cerr << "GigE stream configured." << endl;
//         cerr << "Local IP: " << streamGEV->GetLocalIPAddress().GetAscii() << endl;
//         cerr << "Local port: " << streamGEV->GetLocalPort() << endl;
//     }
// }

// // ==============================================
// // 7. Allocate and queue stream buffers
// // ==============================================

// using BufferList = vector<unique_ptr<PvBuffer>>;

// void CreateStreamBuffers(PvDevice *device, PvStream *stream, BufferList &buffers)
// {
//     uint32_t payloadSize = device->GetPayloadSize();
//     uint32_t count = std::min(BUFFER_COUNT, stream->GetQueuedBufferMaximum());

//     if (payloadSize == 0 || count == 0)
//     {
//         throw runtime_error("Invalid payload size or buffer count");
//     }

//     cerr << "Payload size: " << payloadSize << " bytes" << endl;
//     cerr << "Buffer count: " << count << endl;

//     buffers.reserve(count);

//     for (uint32_t i = 0; i < count; ++i)
//     {
//         auto buffer = make_unique<PvBuffer>();
//         CheckResult(buffer->Alloc(payloadSize), "Buffer allocation");

//         buffers.push_back(std::move(buffer));
//     }

//     for (auto &buffer : buffers)
//     {
//         CheckResult(stream->QueueBuffer(buffer.get()), "QueueBuffer");
//     }

//     cerr << "All buffers queued." << endl;
// }

// // ==============================================
// // 8. Convert PvImage to OpenCV Mat
// // ==============================================

// Mat ConvertImage(PvImage *image)
// {
//     if (image == nullptr)
//         return {};

//     int width = static_cast<int>(image->GetWidth());
//     int height = static_cast<int>(image->GetHeight());

//     if (width <= 0 || height <= 0)
//         return {};

//     // SDK memory is owned by PvBuffer.
//     auto *data = image->GetDataPointer();

//     if (data == nullptr)
//         return {};

//     size_t paddingX = image->GetPaddingX();

//     int cvType;
//     size_t bytesPerPixel;

//     switch (image->GetPixelType())
//     {
//     case PvPixelMono8:

//         cvType = CV_8UC1;
//         bytesPerPixel = 1;
//         break;

//     case PvPixelMono10:
//     case PvPixelMono12:
//     case PvPixelMono14:
//     case PvPixelMono16:

//         cvType = CV_16UC1;
//         bytesPerPixel = 2;
//         break;

//     default:

//         throw runtime_error("Unsupported camera pixel format");
//     }

//     size_t stride = static_cast<size_t>(width) * bytesPerPixel + paddingX;
//     Mat wrapped(height, width, cvType, const_cast<void *>(static_cast<const void *>(data)), stride);

//     // Copy pixels before returning SDK buffer.
//     return wrapped.clone();
// }

// // ==============================================
// // 9. Prepare 8-bit display image
// // ==============================================

// Mat PrepareDisplay(const Mat &rawFrame)
// {
//     if (rawFrame.empty())
//         return {};

//     if (rawFrame.type() == CV_8UC1)
//         return rawFrame;

//     Mat displayFrame;

//     if (rawFrame.type() == CV_16UC1)
//     {
//         normalize(rawFrame, displayFrame, 0, 255, NORM_MINMAX, CV_8UC1);
//     }

//     return displayFrame;
// }

// // ==============================================
// // 10. Fetch and display camera frames
// // ==============================================

// void AcquireImages(PvStream *stream)
// {
//     const string windowName = "MWIR Live Video";

//     namedWindow(windowName, WINDOW_NORMAL);

//     uint64_t frameCount = 0;

//     cerr << "Waiting for frames..." << endl;
//     cerr << "Press ESC or Q to exit." << endl;

//     while (gRunning)
//     {
//         PvBuffer *buffer = nullptr;

//         PvResult operationResult;

//         // Manual Chapter 5 retrieval sequence.
//         PvResult result = stream->RetrieveBuffer(&buffer, &operationResult, 1000);

//         Mat rawFrame;

//         if (result.IsOK() && buffer != nullptr)
//         {
//             try
//             {
//                 if (operationResult.IsOK())
//                 {
//                     if (buffer->GetPayloadType() == PvPayloadTypeImage)
//                     {
//                         PvImage *image = buffer->GetImage();

//                         rawFrame = ConvertImage(image);

//                         if (!rawFrame.empty())
//                         {
//                             ++frameCount;

//                             if (frameCount == 1)
//                             {
//                                 cerr << "First frame received" << endl;
//                                 cerr << "Resolution: " << rawFrame.cols << " x " << rawFrame.rows << endl;
//                                 cerr << "Pixel format: 0x" << hex << static_cast<uint32_t>(image->GetPixelType()) << dec << endl;

//                                 cerr << "Storage depth: " << rawFrame.elemSize1() * 8 << " bits" << endl;
//                             }
//                         }
//                     }
//                 }
//                 else
//                 {
//                     cerr << "Invalid frame: " << operationResult.GetCodeString().GetAscii() << endl;
//                 }
//             }
//             catch (...)
//             {
//                 // Return buffer even if conversion fails.
//                 stream->QueueBuffer(buffer);
//                 throw;
//             }

//             // Requeue both valid and invalid buffers.
//             CheckResult(stream->QueueBuffer(buffer), "Requeue buffer");
//         }
//         else
//         {
//             cerr << "RetrieveBuffer: " << result.GetCodeString().GetAscii() << endl;
//         }

//         // SDK buffer has been returned.
//         // rawFrame owns its independent pixel data.

//         if (!rawFrame.empty())
//         {
//             Mat displayFrame = PrepareDisplay(rawFrame);

//             if (!displayFrame.empty())
//             {
//                 imshow(windowName, displayFrame);
//             }
//         }

//         int key = waitKey(1);

//         if (key == 27 || key == 'q' || key == 'Q')
//         {
//             break;
//         }
//     }

//     cerr << "Total valid frames: "
//          << frameCount << endl;
// }

// // ==============================================
// // 11. Abort and drain queued buffers
// // ==============================================

// bool DrainStream(PvStream *stream)
// {
//     if (stream == nullptr)
//         return true;

//     stream->AbortQueuedBuffers();

//     while (stream->GetQueuedBufferCount() > 0)
//     {
//         PvBuffer *buffer = nullptr;
//         PvResult operationResult;
//         PvResult result = stream->RetrieveBuffer(&buffer, &operationResult, 1000);

//         if (!result.IsOK())
//         {
//             cerr << "Buffer drain failed: " << result.GetCodeString().GetAscii() << endl;

//             return false;
//         }

//         // Do not requeue during shutdown.
//     }

//     return true;
// }

// // ==============================================
// // 12. Main function
// // ==============================================

// int main()
// {
//     signal(SIGINT, SignalHandler);

//     PvSystem system;

//     PvDevice *device = nullptr;
//     PvStream *stream = nullptr;

//     BufferList buffers;

//     PvGenCommand *acquisitionStart = nullptr;
//     PvGenCommand *acquisitionStop = nullptr;

//     bool streamEnabled = false;
//     bool acquisitionStarted = false;

//     int exitCode = 0;

//     try
//     {
//         // Step 1: Discover and select camera.
//         const PvDeviceInfo *deviceInfo =
//             SelectDevice(system);

//         if (deviceInfo == nullptr)
//         {
//             cerr << "Connect and power on camera." << endl;

//             return 0;
//         }

//         // Step 2: Connect.
//         device = ConnectToDevice(deviceInfo);

//         // Step 3: Open stream.
//         stream = OpenStream(deviceInfo);

//         // Step 4: Configure stream.
//         ConfigureStream(device, stream);

//         // Step 5: Allocate and queue buffers.
//         CreateStreamBuffers(device, stream, buffers);

//         // Step 6: Access GenICam commands.
//         PvGenParameterArray *parameters = device->GetParameters();

//         if (parameters == nullptr)
//         {
//             throw runtime_error("Camera parameters unavailable");
//         }

//         acquisitionStart = dynamic_cast<PvGenCommand *>(parameters->Get("AcquisitionStart"));
//         acquisitionStop = dynamic_cast<PvGenCommand *>(parameters->Get("AcquisitionStop"));

//         if (acquisitionStart == nullptr || acquisitionStop == nullptr)
//         {
//             throw runtime_error("Acquisition commands unavailable");
//         }

//         // Step 7: Enable stream.
//         CheckResult(device->StreamEnable(), "StreamEnable");

//         streamEnabled = true;

//         // Step 8: Start camera acquisition.
//         CheckResult(acquisitionStart->Execute(), "AcquisitionStart");

//         acquisitionStarted = true;

//         cerr << "Acquisition started." << endl;

//         // Step 9: Fetch and display frames.
//         AcquireImages(stream);
//     }
//     catch (const exception &e)
//     {
//         cerr << "ERROR: " << e.what() << endl;
//         exitCode = 1;
//     }

//     // ==========================================
//     // Shutdown sequence
//     // ==========================================

//     cerr << "Stopping acquisition..." << endl;

//     // Step 10: Stop camera acquisition.
//     if (acquisitionStarted &&
//         acquisitionStop != nullptr)
//     {
//         if (!acquisitionStop->Execute().IsOK())
//             exitCode = 1;
//     }

//     // Step 11: Disable streaming.
//     if (streamEnabled && device != nullptr)
//     {
//         if (!device->StreamDisable().IsOK())
//             exitCode = 1;
//     }

//     // Step 12: Abort and retrieve queued buffers.
//     bool drained = DrainStream(stream);

//     if (!drained)
//         exitCode = 1;

//     // Step 13: Release stream.
//     // Keep buffers alive until stream is closed.
//     if (stream != nullptr)
//     {
//         stream->Close();
//         PvStream::Free(stream);
//         stream = nullptr;
//     }

//     // Step 14: Free buffer memory.
//     buffers.clear();

//     // Step 15: Disconnect camera.
//     if (device != nullptr)
//     {
//         device->Disconnect();
//         PvDevice::Free(device);
//         device = nullptr;
//     }

//     destroyAllWindows();

//     cerr << "Application closed." << endl;

//     return exitCode;
// }
//================================@2=================================================

/*
 * Project : MWIR Camera Acquisition
 * OS      : Ubuntu 20.04 LTS
 * SDK     : Pleora eBUS SDK
 * Library : OpenCV 4.x
 *
 * Acquisition approach:
 * PvStreamSample - Chapter 5
 * Pleora C++ API Quick Start Guide
 * Document ID: QSG-0026
 */

#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include <stdexcept>
#include <csignal>
#include <cstdint>
#include <limits>

#include <PvSystem.h>
#include <PvInterface.h>
#include <PvDeviceInfo.h>

#include <PvDevice.h>
#include <PvDeviceGEV.h>

#include <PvStream.h>
#include <PvStreamGEV.h>

#include <PvBuffer.h>
#include <PvImage.h>
#include <PvPixelType.h>

#include <PvGenParameterArray.h>
#include <PvGenCommand.h>

#include <opencv2/opencv.hpp>

using namespace std;

constexpr uint32_t BUFFER_COUNT = 16;
volatile std::sig_atomic_t gRunning = 1;

// ==============================================
// 1. Signal handler
// ==============================================

void SignalHandler(int)
{
    gRunning = 0;
}

// ==============================================
// 2. SDK error checking
// ==============================================

void CheckResult(
    const PvResult &result,
    const char *operation)
{
    if (!result.IsOK())
    {
        throw runtime_error(string(operation) + ": " + result.GetCodeString().GetAscii() + " - " + result.GetDescription().GetAscii());
    }
}

// QueueBuffer can report Pending when the stream accepts a buffer.
// Check the queue count before accepting that status.
void QueueBufferChecked(PvStream *stream, PvBuffer *buffer)
{
    if (stream == nullptr || buffer == nullptr)
    {
        throw runtime_error("QueueBuffer: null stream or buffer");
    }

    const auto before = stream->GetQueuedBufferCount();
    PvResult result = stream->QueueBuffer(buffer);
    const auto after = stream->GetQueuedBufferCount();

    if (result.IsOK() || (result.IsPending() && after > before))
    {
        return;
    }

    throw runtime_error(
        string("QueueBuffer failed: ") +
        result.GetCodeString().GetAscii() + " - " +
        result.GetDescription().GetAscii() +
        " | Queued before: " + to_string(before) +
        " | Queued after: " + to_string(after));
}

// ==============================================
// 3. Discover and select camera
// ==============================================

const PvDeviceInfo *SelectDevice(PvSystem &system)
{
    cout << "Searching for cameras..." << endl;

    CheckResult(system.Find(), "Device discovery");

    vector<const PvDeviceInfo *> devices;

    for (uint32_t i = 0;
         i < system.GetInterfaceCount(); ++i)
    {
        const PvInterface *interface =
            system.GetInterface(i);

        if (interface == nullptr)
            continue;

        for (uint32_t j = 0;
             j < interface->GetDeviceCount(); ++j)
        {
            const PvDeviceInfo *info =
                interface->GetDeviceInfo(j);

            if (info != nullptr)
            {
                devices.push_back(info);

                cout << devices.size() << ". " << info->GetDisplayID().GetAscii() << endl;
            }
        }
    }

    if (devices.empty())
    {
        cout << "No camera detected." << endl;
        return nullptr;
    }

    size_t selection = 1;

    if (devices.size() > 1)
    {
        cout << "Select camera number: ";

        if (!(cin >> selection) ||
            selection == 0 ||
            selection > devices.size())
        {
            throw runtime_error(
                "Invalid camera selection");
        }
    }

    return devices[selection - 1];
}

// ==============================================
// 4. Connect to device
// ==============================================

PvDevice *ConnectToDevice(const PvDeviceInfo *deviceInfo)
{
    PvResult result;

    PvDevice *device = PvDevice::CreateAndConnect(deviceInfo, &result);

    if (!result.IsOK())
    {
        if (device != nullptr)
        {
            device->Disconnect();
            PvDevice::Free(device);
        }

        CheckResult(result, "Connect  TO Device");
    }

    if (device == nullptr)
        throw runtime_error("Null device pointer");

    cout << "Camera connected." << endl;

    return device;
}

// ==============================================
// 5. Open image stream
// ==============================================

PvStream *OpenStream(
    const PvDeviceInfo *deviceInfo)
{
    PvResult result;
    PvStream *stream = PvStream::CreateAndOpen(deviceInfo, &result);

    if (!result.IsOK())
    {
        if (stream != nullptr)
        {
            stream->Close();
            PvStream::Free(stream);
        }

        CheckResult(result, "OpenStream");
    }

    if (stream == nullptr)
        throw runtime_error("Null stream pointer");

    cout << "Image stream opened." << endl;

    return stream;
}

// ==============================================
// 6. Configure stream
// ==============================================

void ConfigureStream(PvDevice *device, PvStream *stream)
{
    PvDeviceGEV *deviceGEV = dynamic_cast<PvDeviceGEV *>(device);

    if (deviceGEV != nullptr)
    {
        PvStreamGEV *streamGEV = dynamic_cast<PvStreamGEV *>(stream);

        if (streamGEV == nullptr)
        {
            throw runtime_error("Invalid GigE stream");
        }

        CheckResult(deviceGEV->NegotiatePacketSize(), "NegotiatePacketSize");
        CheckResult(deviceGEV->SetStreamDestination(streamGEV->GetLocalIPAddress(), streamGEV->GetLocalPort()), "SetStreamDestination");

        cout << "GigE stream configured." << endl;
        cout << "Local IP: " << streamGEV->GetLocalIPAddress().GetAscii() << endl;
        cerr << "Local port: " << streamGEV->GetLocalPort() << endl;
    }
}

// ==============================================
// 7. Allocate and queue stream buffers
// ==============================================

using BufferList = vector<unique_ptr<PvBuffer>>;

void CreateStreamBuffers(PvDevice *device, PvStream *stream, BufferList &buffers)
{
    uint32_t payloadSize = device->GetPayloadSize();

    uint32_t count = std::min(BUFFER_COUNT, stream->GetQueuedBufferMaximum());

    if (payloadSize == 0 || count == 0)
    {
        throw runtime_error("Invalid payload size or buffer count");
    }

    cout << "Payload size: " << payloadSize << " bytes" << endl;
    cout << "Buffer count: " << count << endl;

    buffers.reserve(count);

    for (uint32_t i = 0; i < count; ++i)
    {
        auto buffer = make_unique<PvBuffer>();
        CheckResult(buffer->Alloc(payloadSize), "Buffer allocation");

        buffers.push_back(std::move(buffer));
    }

    for (auto &buffer : buffers)
    {
        QueueBufferChecked(stream, buffer.get());
    }

    cout << "All buffers queued. Current queue count: " << stream->GetQueuedBufferCount() << endl;
}

// ==============================================
// 8. Convert PvImage to OpenCV Mat
// ==============================================

cv::Mat ConvertImage(PvImage *image)
{
    if (image == nullptr)
        return {};

    int width = static_cast<int>(image->GetWidth());
    int height = static_cast<int>(image->GetHeight());

    if (width <= 0 || height <= 0)
        return {};

    // SDK memory is owned by PvBuffer.
    auto *data = image->GetDataPointer();

    if (data == nullptr)
        return {};

    size_t paddingX = image->GetPaddingX();

    int cvType;
    size_t bytesPerPixel;

    switch (image->GetPixelType())
    {
    case PvPixelMono8:

        cvType = CV_8UC1;
        bytesPerPixel = 1;
        break;

    case PvPixelMono10:
    case PvPixelMono12:
    case PvPixelMono14:
    case PvPixelMono16:

        cvType = CV_16UC1;
        bytesPerPixel = 2;
        break;

    default:

        throw runtime_error("Unsupported camera pixel format");
    }

    size_t stride = static_cast<size_t>(width) * bytesPerPixel + paddingX;
    cv::Mat wrapped(height, width, cvType, const_cast<void *>(static_cast<const void *>(data)), stride);

    // Copy pixels before returning SDK buffer.
    return wrapped.clone();
}

// ==============================================
// 9. Prepare 8-bit display image
// ==============================================

cv::Mat PrepareDisplay(const cv::Mat &rawFrame)
{
    if (rawFrame.empty())
        return {};

    if (rawFrame.type() == CV_8UC1)
        return rawFrame;

    cv::Mat displayFrame;

    if (rawFrame.type() == CV_16UC1)
    {
        cv::normalize(rawFrame, displayFrame, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    }

    return displayFrame;
}

// ==============================================
// 10. Fetch and display camera frames
// ==============================================

void AcquireImages(PvStream *stream)
{
    const string windowName = "MWIR Live Video";

    cv::namedWindow(windowName, cv::WINDOW_NORMAL);

    uint64_t frameCount = 0;

    cout << "Waiting for frames..." << endl;
    cout << "Press ESC or Q to exit." << endl;

    while (gRunning)
    {
        PvBuffer *buffer = nullptr;

        PvResult operationResult;

        // Manual Chapter 5 retrieval sequence.
        PvResult result = stream->RetrieveBuffer(&buffer, &operationResult, 1000);

        cv::Mat rawFrame;

        if (result.IsOK() && buffer != nullptr)
        {
            try
            {
                if (operationResult.IsOK())
                {
                    if (buffer->GetPayloadType() == PvPayloadTypeImage)
                    {
                        PvImage *image = buffer->GetImage();

                        rawFrame = ConvertImage(image);

                        if (!rawFrame.empty())
                        {
                            ++frameCount;

                            if (frameCount == 1)
                            {
                                cout << "First frame received" << endl;
                                cout << "Resolution: " << rawFrame.cols << " x " << rawFrame.rows << endl;
                                cout << "Pixel format: 0x" << hex << static_cast<uint32_t>(image->GetPixelType()) << dec << endl;

                                cout << "Storage depth: " << rawFrame.elemSize1() * 8 << " bits" << endl;
                            }
                        }
                    }
                }
                else
                {
                    cerr << "Invalid frame: " << operationResult.GetCodeString().GetAscii() << endl;
                }
            }
            catch (...)
            {
                // Return buffer even if conversion fails.
                stream->QueueBuffer(buffer);
                throw;
            }

            // Requeue both valid and invalid buffers.
            QueueBufferChecked(stream, buffer);
        }
        else
        {
            cerr << "RetrieveBuffer: " << result.GetCodeString().GetAscii() << endl;
        }

        // SDK buffer has been returned.
        // rawFrame owns its independent pixel data.

        if (!rawFrame.empty())
        {
            cv::Mat displayFrame = PrepareDisplay(rawFrame);

            if (!displayFrame.empty())
            {
                cv::imshow(windowName, displayFrame);
            }
        }

        int key = cv::waitKey(1);

        if (key == 27 || key == 'q' || key == 'Q')
        {
            break;
        }
    }

    cout << "Total valid frames: "
         << frameCount << endl;
}

// ==============================================
// 11. Abort and drain queued buffers
// ==============================================

bool DrainStream(PvStream *stream)
{
    if (stream == nullptr)
        return true;

    stream->AbortQueuedBuffers();

    while (stream->GetQueuedBufferCount() > 0)
    {
        PvBuffer *buffer = nullptr;
        PvResult operationResult;
        PvResult result = stream->RetrieveBuffer(&buffer, &operationResult, 1000);

        if (!result.IsOK())
        {
            cerr << "Buffer drain failed: " << result.GetCodeString().GetAscii() << endl;

            return false;
        }

        // Do not requeue during shutdown.
    }

    return true;
}

// ==============================================
// 12. Main function
// ==============================================

int main()
{
    signal(SIGINT, SignalHandler);

    PvSystem system;

    PvDevice *device = nullptr;
    PvStream *stream = nullptr;

    BufferList buffers;

    PvGenCommand *acquisitionStart = nullptr;
    PvGenCommand *acquisitionStop = nullptr;

    bool streamEnabled = false;
    bool acquisitionStarted = false;

    int exitCode = 0;

    try
    {
        // Step 1: Discover and select camera.
        const PvDeviceInfo *deviceInfo =
            SelectDevice(system);

        if (deviceInfo == nullptr)
        {
            cout << "Connect and power on camera." << endl;

            return 0;
        }

        // Step 2: Connect.
        device = ConnectToDevice(deviceInfo);

        // Step 3: Open stream.
        stream = OpenStream(deviceInfo);

        // Step 4: Configure stream.
        ConfigureStream(device, stream);

        // Step 5: Allocate and queue buffers.
        CreateStreamBuffers(device, stream, buffers);

        // Step 6: Access GenICam commands.
        PvGenParameterArray *parameters = device->GetParameters();

        if (parameters == nullptr)
        {
            throw runtime_error("Camera parameters unavailable");
        }

        acquisitionStart = dynamic_cast<PvGenCommand *>(parameters->Get("AcquisitionStart"));
        acquisitionStop = dynamic_cast<PvGenCommand *>(parameters->Get("AcquisitionStop"));

        if (acquisitionStart == nullptr || acquisitionStop == nullptr)
        {
            throw runtime_error("Acquisition commands unavailable");
        }

        // Step 7: Enable stream.
        CheckResult(device->StreamEnable(), "StreamEnable");

        streamEnabled = true;

        // Step 8: Start camera acquisition.
        CheckResult(acquisitionStart->Execute(), "AcquisitionStart");

        acquisitionStarted = true;

        cout << "Acquisition started." << endl;

        // Step 9: Fetch and display frames.
        AcquireImages(stream);
    }
    catch (const exception &e)
    {
        cerr << "ERROR: " << e.what() << endl;
        exitCode = 1;
    }

    // ==========================================
    // Shutdown sequence
    // ==========================================

    cout << "Stopping acquisition..." << endl;

    // Step 10: Stop camera acquisition.
    if (acquisitionStarted &&
        acquisitionStop != nullptr)
    {
        if (!acquisitionStop->Execute().IsOK())
            exitCode = 1;
    }

    // Step 11: Disable streaming.
    if (streamEnabled && device != nullptr)
    {
        if (!device->StreamDisable().IsOK())
            exitCode = 1;
    }

    // Step 12: Abort and retrieve queued buffers.
    bool drained = DrainStream(stream);

    if (!drained)
        exitCode = 1;

    // Step 13: Release stream.
    // Keep buffers alive until stream is closed.
    if (stream != nullptr)
    {
        stream->Close();
        PvStream::Free(stream);
        stream = nullptr;
    }

    // Step 14: Free buffer memory.
    buffers.clear();

    // Step 15: Disconnect camera.
    if (device != nullptr)
    {
        device->Disconnect();
        PvDevice::Free(device);
        device = nullptr;
    }

    cv::destroyAllWindows();

    cout << "Application closed." << endl;

    return exitCode;
}