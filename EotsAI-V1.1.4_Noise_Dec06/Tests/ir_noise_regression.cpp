// Standalone image-processing checks; no camera, GUI or network activity.
// g++ -std=c++17 -O2 -DCPU_ONLY -IInc $(pkg-config --cflags opencv4) Tests/ir_noise_regression.cpp -o /tmp/ir_noise_regression $(pkg-config --libs opencv4)
#include "../Src/ClassicalDetector.cpp"
#include "../Src/ClassicalDetector2.cpp"
#include <cassert>

bool SaveVideo = false, AutoSaveVideo = false, DisplayFrame = false;
UInt8_t AI_Type = 3;
UInt16_t TargetLimit = 1;
union _TgtData_ TgtData;
struct _TargetData_ TargetData;

static cv::Mat addImpulses(const cv::Mat& image, double density, cv::RNG& rng)
{
    cv::Mat result = image.clone();
    for (int y = 0; y < result.rows; ++y)
        for (int x = 0; x < result.cols; ++x)
        {
            const double sample = rng.uniform(0.0, 1.0);
            if (sample < density / 2) result.at<uchar>(y, x) = 0;
            else if (sample < density) result.at<uchar>(y, x) = 255;
        }
    return result;
}

int main(int argc, char** argv)
{
    cv::setNumThreads(1);
    if (argc > 1)
    {
        cv::VideoCapture video(argv[1]);
        assert(video.isOpened());
        ClassicalDetector detector("IRReplay");
        ClassicalDetector2 reference("IRReference");
        const int limit = argc > 2 ? std::stoi(argv[2]) : 300;
        TargetLimit = argc > 3 ? static_cast<UInt16_t>(std::stoi(argv[3])) : 1;
        int frames = 0, outputFrames = 0, referenceOutputFrames = 0;
        int gap = 0, maxGap = 0, dropoutFrames = 0, idChanges = 0, predictedFrames = 0;
        int reportedNoiseFrames = 0, dronePairFrames = 0, reportedWindowFrames = 0;
        std::string reportedPairFlags;
        bool acquired = false;
        UInt16_t lastID = 0;
        double elapsedMs = 0;
        cv::Mat frame;
        while (frames < limit && video.read(frame))
        {
            auto currentFrame = frame.clone();
            auto referenceFrame = frame.clone();
            AI_Type = 3;
            const auto start = std::chrono::steady_clock::now();
            detector.Detector(currentFrame);
            elapsedMs += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            outputFrames += TgtData.TgtDataStruct.TargetCnt > 0;
            if (TgtData.TgtDataStruct.TargetCnt > 0)
            {
                acquired = true;
                gap = 0;
                const auto id = TgtData.TgtDataStruct.TgtData[0].TrackID;
                if (lastID && id != lastID) ++idChanges;
                lastID = id;
                for (const auto& track : DoGContinuityStates.at(&detector).Tracks)
                    if (track.Target.TrackID == id && track.MissedFrames > 0) ++predictedFrames;
            }
            else if (acquired)
            {
                ++dropoutFrames;
                maxGap = std::max(maxGap, ++gap);
            }
            assert(TgtData.TgtDataStruct.TargetCnt <= TargetLimit);
            if (argc > 4 && std::string(argv[4]) == "--check-reported-noise" && frames >= 2200 && frames < 2400)
            {
                bool noise = false, upper = false, lower = false;
                for (int j = 0; j < TgtData.TgtDataStruct.TargetCnt; ++j)
                {
                    const auto& output = TgtData.TgtDataStruct.TgtData[j];
                    noise = noise || (output.Ny > -250 && output.Ny < -170 && output.Nz > -10 && output.Nz < 40);
                    upper = upper || (output.Ny > -80 && output.Ny < 30 && output.Nz < -170);
                    lower = lower || (output.Ny > 150 && output.Ny < 300 && output.Nz > 50 && output.Nz < 150);
                }
                reportedNoiseFrames += noise;
                dronePairFrames += upper && lower;
                reportedPairFlags += upper && lower ? '1' : '0';
                ++reportedWindowFrames;
            }
            AI_Type = 5;
            reference.Detector(referenceFrame);
            referenceOutputFrames += TgtData.TgtDataStruct.TargetCnt > 0;
            ++frames;
        }
        assert(frames > 0);
        std::cout << "REPLAY frames=" << frames << " size=" << frame.cols << 'x' << frame.rows
                  << " current_output_frames=" << outputFrames
                  << " reference_output_frames=" << referenceOutputFrames
                  << " post_acquisition_empty_frames=" << dropoutFrames
                  << " longest_empty_run=" << maxGap << " id_changes=" << idChanges
                  << " predicted_output_frames=" << predictedFrames
                  << " reported_window_frames=" << reportedWindowFrames
                  << " reported_noise_frames=" << reportedNoiseFrames
                  << " drone_pair_frames=" << dronePairFrames
                  << " current_mean_ms=" << elapsedMs / frames << '\n';
        if (!reportedPairFlags.empty()) std::cout << "PAIR_FLAGS " << reportedPairFlags << '\n';
        return 0;
    }
    Config_S cfg;
    cfg.noisefloorkernal = 3;
    cfg.targetscale = 15;
    cfg.saliencystdmultiplier = 2.0;
    cfg.saliencyminthreshold = 10.0;
    cv::RNG rng(7123);

    // Closing must not turn many separate bright specks into a new object,
    // even when the specks persist long enough to pass confirmation.
    for (bool withFeature : {false, true})
    {
        TargetLimit = 2;
        ClassicalDetector detector("IRClusteredSpecks");
        for (int i = 0; i < 20; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            for (int y = 70; y < 102; y += 9)
                for (int x = 140; x < 172; x += 9)
                    cv::rectangle(image, {x, y, 5, 5}, cv::Scalar::all(200), -1);
            if (withFeature)
                cv::circle(image, {65 + i, 120}, 7, cv::Scalar::all(200), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (withFeature && i >= 4 ? 1 : 0));
            if (withFeature && i >= 4)
                assert(TgtData.TgtDataStruct.TgtData[0].Ny < -60);
        }
    }
    TargetLimit = 1;

    // A real compact feature may have two separate hot lobes. Keep that case
    // while rejecting the many-component speck cluster above.
    {
        ClassicalDetector detector("IRTwoLobeFeature");
        for (int i = 0; i < 15; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            cv::circle(image, {100 + i, 110}, 4, cv::Scalar::all(200), -1);
            cv::circle(image, {114 + i, 110}, 4, cv::Scalar::all(200), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (i >= 4 ? 1 : 0));
        }
    }

    // Image position alone must not suppress a persistent IR feature.
    for (UInt16_t targetLimit : {0, 1})
    {
        TargetLimit = targetLimit;
        ClassicalDetector detector("IRStationaryContinuity");
        UInt16_t id = 0;
        for (int i = 0; i < 35; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            cv::circle(image, {130, 100}, 7, cv::Scalar::all(200), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (i >= 4 ? 1 : 0));
            if (i == 4) id = TgtData.TgtDataStruct.TgtData[0].TrackID;
            if (i >= 4) assert(TgtData.TgtDataStruct.TgtData[0].TrackID == id);
        }
    }
    TargetLimit = 1;
    {
        ClassicalDetector detector("IRWeakLocalEvidence");
        UInt16_t id = 0;
        for (int i = 0; i < 20; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            // Once acquired, a smaller/dimmer feature should be measured
            // locally rather than surviving solely as an eight-frame prediction.
            cv::circle(image, {110 + i, 100}, i < 5 ? 7 : (i < 10 ? 3 : (i < 15 ? 2 : 4)),
                cv::Scalar::all(i < 10 ? 200 : 104), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (i >= 4 ? 1 : 0));
            if (i == 4) id = TgtData.TgtDataStruct.TgtData[0].TrackID;
            if (i >= 4)
            {
                assert(TgtData.TgtDataStruct.TgtData[0].TrackID == id);
                for (const auto& track : DoGContinuityStates.at(&detector).Tracks)
                    if (track.Target.TrackID == id) assert(track.MissedFrames == 0);
            }
        }
    }
    {
        ClassicalDetector detector("IRWeakFeatureCannotSeed");
        for (int i = 0; i < 15; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            cv::circle(image, {110 + i, 100}, 2, cv::Scalar::all(104), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == 0);
        }
    }
    {
        ClassicalDetector detector("IRTransientDistractor");
        UInt16_t id = 0;
        for (int i = 0; i < 15; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            // Established feature remains away from the image centre.
            cv::circle(image, {65 + i, 100}, 7, cv::Scalar::all(200), -1);
            // A nearer, unconfirmed flash must not take its output slot,
            // including when the established feature misses a measurement.
            if (i == 7 || i == 8)
                cv::circle(image, {160, 120}, 7, cv::Scalar::all(200), -1);
            if (i == 8) cv::rectangle(image, {55, 85, 40, 30}, cv::Scalar::all(100), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (i >= 4 ? 1 : 0));
            if (i == 4) id = TgtData.TgtDataStruct.TgtData[0].TrackID;
            if (i >= 4) assert(TgtData.TgtDataStruct.TgtData[0].TrackID == id);
        }
        // Prediction is bounded: a missing feature must eventually expire.
        for (int miss = 1; miss <= 9; ++miss)
        {
            cv::Mat blank(240, 320, CV_8UC3, cv::Scalar::all(100));
            detector.Detector(blank);
            assert(TgtData.TgtDataStruct.TargetCnt == (miss <= 8 ? 1 : 0));
        }
    }

    // Compare against the actual reference implementation, including its
    // double cleanup pass. The only additional step is grayscale median.
    for (bool hot : {false, true})
    {
        Config_S defaults;
        defaults.detectHotTarget = hot;
        cv::Mat image(240, 320, CV_8UC1, cv::Scalar(120));
        cv::circle(image, {160, 120}, 7, cv::Scalar(hot ? 200 : 40), -1);
        image = addImpulses(image, 0.03, rng);
        auto expected = thermalSaliency(_irDenoise(image, 3), defaults);
        auto actual = _thermalSaliency(image, defaults);
        assert(cv::norm(actual, expected, cv::NORM_INF) == 0);
        for (int pass = 0; pass < 2; ++pass)
        {
            cleanMask(expected, defaults);
            _cleanThermalMask(actual, defaults);
            assert(cv::norm(actual, expected, cv::NORM_INF) == 0);
        }
        assert(actual.at<uchar>(120, 160) == 255);
        assert(cv::countNonZero(actual) < 250);
    }

    // A transient bright patch must not be exported. A persistent moving
    // feature must become visible on the fifth consecutive observation.
    for (int observations : {1, 4, 5})
    {
        ClassicalDetector detector("IRConfirmation");
        for (int i = 0; i < observations; ++i)
        {
            cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
            cv::circle(image, {130 + i * 2, 100}, 7, cv::Scalar::all(200), -1);
            detector.Detector(image);
            assert(TgtData.TgtDataStruct.TargetCnt == (i >= 4 ? 1 : 0));
        }
        cv::Mat blank(240, 320, CV_8UC3, cv::Scalar::all(100));
        detector.Detector(blank);
        assert(TgtData.TgtDataStruct.TargetCnt == (observations >= 5 ? 1 : 0));
        if (observations < 5)
        {
            // Missing evidence resets confirmation rather than accumulating
            // separate flashes into a confirmed detection.
            for (int i = 0; i < 4; ++i)
            {
                cv::Mat image(240, 320, CV_8UC3, cv::Scalar::all(100));
                cv::circle(image, {140 + i * 2, 100}, 7, cv::Scalar::all(200), -1);
                detector.Detector(image);
                assert(TgtData.TgtDataStruct.TargetCnt == 0);
            }
        }
    }

    // Both impulse polarities, on both a flat background and a smooth ramp.
    for (bool ramp : {false, true})
        for (double density : {0.01, 0.03, 0.05})
        {
            cv::Mat clean(240, 320, CV_8UC1, cv::Scalar(100));
            if (ramp)
                for (int y = 0; y < clean.rows; ++y)
                    for (int x = 0; x < clean.cols; ++x)
                        clean.at<uchar>(y, x) = 60 + x / 4;
            const auto noisy = addImpulses(clean, density, rng);
            const auto original = noisy.clone();
            const auto filtered = _irDenoise(noisy, 3);
            const double before = cv::norm(noisy, clean, cv::NORM_L1);
            const double after = cv::norm(filtered, clean, cv::NORM_L1);
            assert(after < before * 0.10);
            assert(cv::norm(noisy, original, cv::NORM_INF) == 0);
            const auto mask = _thermalSaliency(noisy, cfg);
            assert(mask.type() == CV_8UC1 && mask.size() == clean.size());
            assert(cv::countNonZero(mask) < clean.total() * 0.001);
        }

    // Small bright/dark features still produce a local response, even with a
    // central impulse of the opposite polarity. Check the image mask directly.
    for (bool hot : {false, true})
    {
        cfg.detectHotTarget = hot;
        cv::Mat image(120, 160, CV_8UC1, cv::Scalar(120));
        cv::circle(image, {80, 60}, 4, cv::Scalar(hot ? 200 : 40), -1);
        image.at<uchar>(60, 80) = hot ? 0 : 255;
        const auto original = image.clone();
        const auto mask = _thermalSaliency(image, cfg);
        assert(mask.at<uchar>(60, 80) == 255);
        assert(cv::countNonZero(mask(cv::Rect(75, 55, 11, 11))) >= 25);
        assert(cv::countNonZero(mask) <= 81);
        assert(cv::norm(image, original, cv::NORM_INF) == 0);
    }

    // Filtering before area resizing must not turn isolated native-resolution
    // impulses into lower-resolution bright/dark patches.
    cv::Mat large(480, 1280, CV_8UC1, cv::Scalar(100));
    for (int y = 8; y < large.rows - 8; y += 12)
        for (int x = 8; x < large.cols - 8; x += 12)
            large.at<uchar>(y, x) = (x / 12) % 2 ? 0 : 255;
    const auto original = large.clone();
    cv::Mat reduced;
    cv::resize(_irDenoise(large, 3), reduced, {640, 240}, 0, 0, cv::INTER_AREA);
    assert(cv::norm(reduced, cv::Mat(reduced.size(), CV_8UC1, cv::Scalar(100)), cv::NORM_INF) == 0);
    ClassicalDetector detector("IRNoiseOnly");
    detector.Detector(large);
    assert(TgtData.TgtDataStruct.TargetCnt == 0);
    assert(cv::norm(large, original, cv::NORM_INF) == 0);

    assert(_thermalSaliency(cv::Mat(), cfg).empty());
    const cv::Mat onePixel(1, 1, CV_8UC1, cv::Scalar(120));
    assert(cv::countNonZero(_thermalSaliency(onePixel, cfg)) == 0);
    std::cerr << "PASS: clustered-speck rejection with concurrent feature preservation, two-lobe features, stationary continuity, confirmed output priority, local weak-feature measurements without weak acquisition, bounded prediction, reference mask parity, five-frame confirmation and reset, salt/pepper suppression, smooth backgrounds, hot/cold feature preservation, input preservation, empty/tiny images.\n";
}
