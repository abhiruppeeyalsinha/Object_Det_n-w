#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <cctype>

using namespace cv;
using namespace std;


namespace fs = std::filesystem;

// ---------- LWIR Configuration ----------
const double GAMMA = 0.85;
const double CONTRAST = 0.82;
const double BRIGHTNESS = 15.0;
const double BLUR_SIGMA = 0.7;
const double NOISE_SIGMA = 0.8;
const float SMOOTH = 0.95f;

Ptr<CLAHE> clahe = createCLAHE(1.2, Size(8, 8));
RNG rng(getTickCount());

// Temporal smoothing state
bool limits_initialized = false;
Vec2f limits(0.0f, 255.0f);

// Generate Look-Up Table (LUT)
Mat generate_lut() {
    Mat lut(1, 256, CV_8U);
    uchar* p = lut.data;
    for (int i = 0; i < 256; ++i) {
        double val = 255.0 - (pow(i / 255.0, GAMMA) * 255.0 * CONTRAST + BRIGHTNESS);
        p[i] = static_cast<uchar>(clamp(val, 0.0, 255.0));
    }
    return lut;
}

Mat lut = generate_lut();

// ---------- LWIR Black Hot Conversion ----------
Mat convert(const Mat& frame) {
    Mat gray, filtered_gray;
    cvtColor(frame, gray, COLOR_BGR2GRAY);

    // Fix: Use a separate destination matrix
    bilateralFilter(gray, filtered_gray, 7, 55, 45);

    // Subsample every 4th pixel from the filtered image
    vector<uchar> vals;
    vals.reserve((filtered_gray.rows / 4 + 1) * (filtered_gray.cols / 4 + 1));
    for (int r = 0; r < filtered_gray.rows; r += 4) {
        const uchar* row_ptr = filtered_gray.ptr<uchar>(r);
        for (int c = 0; c < filtered_gray.cols; c += 4) { vals.push_back(row_ptr[c]); }
    }

    size_t n = vals.size();
    size_t idx2 = static_cast<size_t>(0.02 * n);
    size_t idx98 = static_cast<size_t>(0.98 * n);

    nth_element(vals.begin(), vals.begin() + idx2, vals.end());
    nth_element(vals.begin() + idx2 + 1, vals.begin() + idx98, vals.end());

    Vec2f current(static_cast<float>(vals[idx2]), static_cast<float>(vals[idx98]));

    if (!limits_initialized) {
        limits = current;
        limits_initialized = true;
    }
    else {
        limits = SMOOTH * limits + (1.0f - SMOOTH) * current;
    }

    float low = limits[0];
    float high = limits[1];
    float denom = std::max(high - low, 1.0f);

    // Normalize using filtered_gray
    Mat gray_f, gray_norm, clahe_out, blended, ir;
    filtered_gray.convertTo(gray_f, CV_32F);
    gray_f = (gray_f - low) * (255.0f / denom);


    gray_f.convertTo(gray_norm, CV_8U);

    clahe->apply(gray_norm, clahe_out);

    addWeighted(gray_norm, 0.85, clahe_out, 0.15, 0.0, blended);

    LUT(blended, lut, ir);

    if (BLUR_SIGMA > 0) { GaussianBlur(ir, ir, Size(0, 0), BLUR_SIGMA, BLUR_SIGMA); }

    // Add Gaussian noise
    Mat ir_f;
    ir.convertTo(ir_f, CV_32F);
    Mat noise(ir.size(), CV_32F);
    rng.fill(noise, RNG::NORMAL, 0.0, NOISE_SIGMA);
    ir_f += noise;

    Mat result;
    Mat clipped;
    threshold(ir_f, clipped, 255.0, 255.0, THRESH_TRUNC);
    max(clipped, 0.0, clipped);
    clipped.convertTo(result, CV_8U);

    return result;
}
// ---------- Main Program ----------
int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " [--image <path> | --vid <path>]\n";
        return -1;
    }

    string flag = argv[1];
    fs::path src(argv[2]);

    if (!fs::is_regular_file(src)) {
        cerr << "Error: File not found: " << src << "\n";
        return -1;
    }

    // ---------- Sequential Output Folders ----------
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%b%d");

    fs::path root = fs::path("LWIR_Output") / ss.str();
    fs::create_directories(root);

    int count = 1;
    for (const auto& entry : fs::directory_iterator(root)) {
        if (entry.is_directory()) {
            string dirname = entry.path().filename().string();
            if (all_of(dirname.begin(), dirname.end(), ::isdigit)) {
                count = max(count, std::stoi(dirname) + 1);
            }
        }
    }

    fs::path dst = root / std::to_string(count);
    fs::create_directories(dst);

    // ---------- Image / Video Processing ----------
    if (flag == "--image") {
        Mat frame = imread(src.string());
        if (frame.empty()) {
            std::cerr << "Error: Invalid image\n";
            return -1;
        }

        Mat ir = convert(frame);
        fs::path out_path = dst / (src.stem().string() + "_LWIR.png");
        if (!imwrite(out_path.string(), ir)) {
            std::cerr << "Error: Image saving failed\n";
            return -1;
        }

        imshow("LWIR Black Hot", ir);
        waitKey(0);

    }
    else if (flag == "--vid") {
        VideoCapture cap(src.string());
        if (!cap.isOpened()) {
            cerr << "Error: Invalid video\n";
            return -1;
        }

        int w = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
        int h = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));
        double fps = cap.get(CAP_PROP_FPS);

        fs::path out_path = dst / (src.stem().string() + "_LWIR.avi");
        VideoWriter out(out_path.string(), VideoWriter::fourcc('M', 'J', 'P', 'G'), fps > 0 ? fps : 25.0, Size(w, h),
            false // Grayscale output
        );

        if (!out.isOpened()) {
            std::cerr << "Error: VideoWriter failed\n";
            return -1;
        }

        Mat frame, ir;
        while (cap.read(frame)) {
            if (frame.empty()) break;

            ir = convert(frame);
            out.write(ir);
            imshow("LWIR Black Hot", ir);

            char key = static_cast<char>(waitKey(1));
            if (key == 27 || key == 'q') {
                break;
            }
        }

        cap.release();
        out.release();
    }
    else {
        cerr << "Unknown argument flag: " << flag << "\n";
        return -1;
    }

    destroyAllWindows();
    cerr << "[SAVED] " << dst << "\n";
    return 0;
}