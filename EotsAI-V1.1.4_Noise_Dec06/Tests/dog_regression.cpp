// Standalone detector checks without camera threads, GUI or C4I networking.
// Build command is documented in DOG_BLUR_ANALYSIS.md.
#include "../Src/ClassicalDetector.cpp"
#include <cassert>

bool SaveVideo = false, AutoSaveVideo = false, DisplayFrame = false;
UInt8_t AI_Type = 4;
UInt16_t TargetLimit = 1;
union _TgtData_ TgtData;
struct _TargetData_ TargetData;

static cv::Mat target(int x, double blur = 0)
{
    cv::Mat frame(360, 640, CV_8UC3, cv::Scalar::all(180));
    cv::circle(frame, {x, 160}, 4, cv::Scalar::all(60), -1);
    if (blur > 0) cv::GaussianBlur(frame, frame, {0, 0}, blur);
    return frame;
}

int main(int argc, char **argv)
{
    cv::setNumThreads(1);
    if (argc > 1)
    {
        cv::VideoCapture video(argv[1]);
        assert(video.isOpened());
        ClassicalDetector detector("Replay");
        TargetLimit = argc > 2 ? static_cast<UInt16_t>(std::stoi(argv[2])) : 5;
        size_t frameLimit = 650, skipFrames = 0;
        std::string snapshot;
        for (int i = 3; i < argc; ++i)
        {
            const std::string option = argv[i];
            if (option == "--frames" || option == "--skip")
            {
                assert(i + 1 < argc);
                const auto value = std::stoul(argv[++i]);
                if (option == "--frames") frameLimit = value;
                else skipFrames = value;
            }
            else snapshot = option;
        }
        for (size_t i = 0; i < skipFrames; ++i) assert(video.grab());
        std::vector<double> durations;
        size_t maxOutput = 0;
        cv::Mat frame;
        while (durations.size() < frameLimit && video.read(frame))
        {
            const auto start = std::chrono::steady_clock::now();
            detector.Detector(frame);
            durations.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            maxOutput = std::max(maxOutput, static_cast<size_t>(TgtData.TgtDataStruct.TargetCnt));
            assert(TargetLimit == 0 || TgtData.TgtDataStruct.TargetCnt <= TargetLimit);
            if (!snapshot.empty() && durations.size() == 135)
            {
                cv::imwrite(snapshot, frame);
                break; // Optional short visual comparison at the affected section.
            }
        }
        assert(!durations.empty());
        std::sort(durations.begin(), durations.end());
        std::cerr << "REPLAY frames=" << durations.size() << " source_start=" << skipFrames << " median_ms=" << durations[durations.size()/2]
                  << " max_output=" << maxOutput << '\n';
        return 0;
    }
    {
        ClassicalDetector detector("ObservedBeforePrediction");
        TargetLimit = 2;
        for (int i = 0; i < 4; ++i)
        {
            auto frame = target(300+i*2);
            cv::circle(frame, {340+i*2, 160}, 4, cv::Scalar::all(60), -1);
            detector.Detector(frame);
        }
        const auto &before = DoGContinuityStates.at(&detector).Tracks;
        std::vector<UInt16_t> originalIDs;
        for (const auto &track : before) originalIDs.push_back(track.Target.TrackID);
        cv::Mat sides(360, 640, CV_8UC3, cv::Scalar::all(180));
        cv::circle(sides, {120, 160}, 4, cv::Scalar::all(60), -1);
        cv::circle(sides, {520, 160}, 4, cv::Scalar::all(60), -1);
        detector.Detector(sides);
        const auto &hidden = DoGContinuityStates.at(&detector).Tracks;
        assert(TgtData.TgtDataStruct.TargetCnt == 2);
        for (int n = 0; n < 2; ++n)
        {
            const auto id = TgtData.TgtDataStruct.TgtData[n].TrackID;
            bool current = false;
            for (const auto &track : hidden)
                if (track.Target.TrackID == id && track.MissedFrames == 0) current = true;
            assert(current); // central predictions must not displace live detections
        }
        assert(hidden.size() <= 4);
        auto returned = target(310);
        cv::circle(returned, {350, 160}, 4, cv::Scalar::all(60), -1);
        detector.Detector(returned);
        for (int n = 0; n < 2; ++n)
        {
            const auto id = TgtData.TgtDataStruct.TgtData[n].TrackID;
            assert(std::find(originalIDs.begin(), originalIDs.end(), id) != originalIDs.end());
        }
        // Hidden predictions retain the same expiry budget as visible ones.
        for (int miss = 1; miss <= 9; ++miss)
        {
            cv::Mat frame(360, 640, CV_8UC3, cv::Scalar::all(180));
            cv::circle(frame, {120 + miss*2, 160}, 4, cv::Scalar::all(60), -1);
            cv::circle(frame, {520 - miss*2, 160}, 4, cv::Scalar::all(60), -1);
            detector.Detector(frame);
            const auto &pool = DoGContinuityStates.at(&detector).Tracks;
            assert(pool.size() <= 4);
            int remaining = 0;
            for (const auto &track : pool)
                if (std::find(originalIDs.begin(), originalIDs.end(), track.Target.TrackID) != originalIDs.end())
                {
                    ++remaining;
                    assert(!track.OutputSelected && track.MissedFrames == miss);
                }
            assert(remaining == (miss <= 8 ? 2 : 0));
        }
        TargetLimit = 1;
    }
    {
        ClassicalDetector detector("ColdStartBlur");
        for (int i = 0; i < 6; ++i)
        {
            auto frame = target(280 + 2*i, 5);
            detector.Detector(frame);
            assert(TgtData.TgtDataStruct.TargetCnt == (i < 2 ? 0 : 1));
            if (i >= 2) assert(DoGContinuityStates.at(&detector).Tracks[0].MissedFrames == 0);
        }
    }
    {
        ClassicalDetector detector("LowContrastAcquisition");
        for (int i = 0; i < 6; ++i)
        {
            cv::Mat frame(360, 640, CV_8UC3, cv::Scalar::all(180));
            cv::circle(frame, {280 + i*2, 160}, 4, cv::Scalar::all(170), -1);
            detector.Detector(frame);
            assert(TgtData.TgtDataStruct.TargetCnt == (i < 2 ? 0 : 1));
        }
    }
    {
        ClassicalDetector detector("BackgroundNoise");
        cv::RNG random(12345);
        for (int i = 0; i < 20; ++i)
        {
            cv::Mat noise(360, 640, CV_16SC3), base(360, 640, CV_16SC3, cv::Scalar::all(180)), frame;
            random.fill(noise, cv::RNG::NORMAL, 0, 2);
            cv::Mat noisy = base + noise;
            noisy.convertTo(frame, CV_8UC3);
            detector.Detector(frame);
            assert(TgtData.TgtDataStruct.TargetCnt == 0);
        }
    }
    {
        ClassicalDetector detector("WeakFlash");
        auto frame = target(280, 5); detector.Detector(frame);
        assert(TgtData.TgtDataStruct.TargetCnt == 0);
        for (int i = 0; i < 4; ++i)
        {
            cv::Mat blank(360, 640, CV_8UC3, cv::Scalar::all(180)); detector.Detector(blank);
            assert(TgtData.TgtDataStruct.TargetCnt == 0);
        }
    }
    {
        ClassicalDetector detector("Synthetic");
        for (int i = 0; i < 4; ++i) { auto frame = target(300 + 2*i); detector.Detector(frame); }
        auto &state = DoGContinuityStates.at(&detector);
        assert(state.Tracks.size() == 1 && state.Tracks[0].Hits >= 2);
        const auto id = state.Tracks[0].Target.TrackID;
        auto blurred = target(308, 5); detector.Detector(blurred);
        assert(state.Tracks.size() == 1 && state.Tracks[0].Target.TrackID == id);
        assert(state.Tracks[0].MissedFrames == 0); // image recovery, not prediction
        const float startX = state.Tracks[0].Centre.x;
        const float velocity = state.Tracks[0].Velocity.x;
        for (int i = 1; i <= 8; ++i)
        {
            cv::Mat blank(360, 640, CV_8UC3, cv::Scalar::all(180)); detector.Detector(blank);
            assert(TgtData.TgtDataStruct.TargetCnt == 1);
            assert(std::abs(state.Tracks[0].Centre.x - (startX + i*velocity)) < 0.01f);
        }
        cv::Mat blank(360, 640, CV_8UC3, cv::Scalar::all(180)); detector.Detector(blank);
        assert(TgtData.TgtDataStruct.TargetCnt == 0);
    }
    {
        ClassicalDetector detector("NearbySharpObject");
        TargetLimit = 2;
        for (int i = 0; i < 4; ++i) { auto frame = target(312 + i*2); detector.Detector(frame); }
        const auto id = DoGContinuityStates.at(&detector).Tracks[0].Target.TrackID;
        auto frame = target(320, 5);
        cv::circle(frame, {340, 160}, 4, cv::Scalar::all(60), -1);
        detector.Detector(frame);
        bool recovered = false;
        for (const auto &track : DoGContinuityStates.at(&detector).Tracks)
            if (track.Target.TrackID == id && track.MissedFrames == 0 && track.BlurRecovered && std::abs(track.Centre.x - 320) < 5)
                recovered = true;
        assert(recovered); // unrelated sharp pixels must not disable target recovery
        TargetLimit = 1;
    }
    {
        ClassicalDetector detector("Reacquisition");
        for (int i = 0; i < 6; ++i) { auto frame = target(300 + i*2); detector.Detector(frame); }
        const auto id = DoGContinuityStates.at(&detector).Tracks[0].Target.TrackID;
        for (int i = 0; i < 2; ++i)
        {
            cv::Mat blank(360, 640, CV_8UC3, cv::Scalar::all(180)); detector.Detector(blank);
        }
        auto frame = target(316); detector.Detector(frame);
        const auto &track = DoGContinuityStates.at(&detector).Tracks[0];
        assert(track.Target.TrackID == id && track.MissedFrames == 0);
        assert(std::abs(track.Velocity.x - 2.0f) < 0.25f);
    }
    {
        ClassicalDetector detector("MergedTargets");
        TargetLimit = 2;
        for (int i = 0; i < 4; ++i)
        {
            auto frame = target(288 + i*2);
            cv::circle(frame, {324+i*2, 160}, 4, cv::Scalar::all(60), -1);
            detector.Detector(frame);
        }
        auto &state = DoGContinuityStates.at(&detector);
        assert(state.Tracks.size() == 2);
        std::vector<UInt16_t> ids;
        for (const auto &track : state.Tracks) ids.push_back(track.Target.TrackID);
        std::sort(ids.begin(), ids.end());
        for (int i = 0; i < 2; ++i)
        {
            cv::Mat frame(360, 640, CV_8UC3, cv::Scalar::all(180));
            cv::rectangle(frame, {296+i*2, 156, 37, 9}, cv::Scalar::all(60), -1);
            detector.Detector(frame);
            assert(state.Tracks.size() == 2);
            for (const auto &track : state.Tracks)
            {
                assert(std::find(ids.begin(), ids.end(), track.Target.TrackID) != ids.end());
                assert(track.MissedFrames == i+1); // merged evidence is ambiguous
                assert(track.Target.BoundingBox.width < 20);
            }
        }
        auto frame = target(300);
        cv::circle(frame, {336, 160}, 4, cv::Scalar::all(60), -1);
        detector.Detector(frame);
        assert(state.Tracks.size() == 2);
        for (const auto &track : state.Tracks)
        {
            assert(track.MissedFrames == 0);
            assert(std::find(ids.begin(), ids.end(), track.Target.TrackID) != ids.end());
        }
        TargetLimit = 1;
    }
    {
        ClassicalDetector detector("Stationary");
        for (int i = 0; i < 14; ++i) { auto frame = target(320); detector.Detector(frame); }
        assert(TgtData.TgtDataStruct.TargetCnt == 0); // suppressed boxes must stay suppressed
    }
    {
        ClassicalDetector detector("Limit");
        TargetLimit = 2;
        for (int i = 0; i < 8; ++i)
        {
            auto frame = target(310 + i*2);
            cv::circle(frame, {400, 120+i*2}, 4, cv::Scalar::all(60), -1);
            if (i > 3) cv::circle(frame, {320, 185}, 4, cv::Scalar::all(60), -1);
            detector.Detector(frame);
            assert(TgtData.TgtDataStruct.TargetCnt <= TargetLimit);
        }
        cv::Mat resized(240, 320, CV_8UC3, cv::Scalar::all(180)); detector.Detector(resized);
        assert(TgtData.TgtDataStruct.TargetCnt == 0);
        cv::Mat empty; detector.Detector(empty);
        assert(DoGContinuityStates.count(&detector) == 0);
    }
    assert(DoGContinuityStates.empty());
    std::cerr << "PASS: observation priority and hidden-track reacquisition, cold-start blur and low-contrast acquisition, weak flash and noise rejection, blur recovery, nearby distractor identity, fractional prediction, expiry, reacquisition, merged-target separation, suppression, target limit, resolution reset, state cleanup.\n";
}
