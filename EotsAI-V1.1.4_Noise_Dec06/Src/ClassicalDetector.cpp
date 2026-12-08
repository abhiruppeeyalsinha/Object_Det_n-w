
#include "ClassicalDetector.h"
#include <unordered_map>
#include <cstdio>

// Per-instance detection and acquisition history. The exported _AIData_ and
// C4I target packet layouts remain unchanged.
namespace
{
	constexpr double IR_ACQUISITION_CONTRAST = 2.2;
	constexpr double IR_RECOVERY_CONTRAST = 2.0;
	struct _DoGContinuityTrack_
	{
		struct _AIData_ Target;
		Point2f Velocity = Point2f(0.0f, 0.0f);
		Int32_t MissedFrames = 0;
		Int32_t Hits = 1;
		bool BlurRecovered = false;
		bool Merged = false;
		bool WeakAcquired = false;
		bool OutputSelected = true;
		Point2f Centre;
		Point2f LastObservedCentre;
	};

	struct _DoGAcquisitionCandidate_
	{
		struct _AIData_ Target;
		Point2f Velocity = Point2f(0.0f, 0.0f);
		int Hits = 1;
	};

	struct _DoGContinuityState_
	{
		vector<_DoGContinuityTrack_> Tracks;
		vector<_DoGAcquisitionCandidate_> PendingAcquisition;
		Size FrameSize;
		UInt16_t NextTrackID = 1;
		unsigned long FrameNumber = 0;
	};

	static unordered_map<const ClassicalDetector*, _DoGContinuityState_> DoGContinuityStates;

	static Point2f _dogBoxCentre(const Rect& Box)
	{
		return Point2f(Box.x + Box.width * 0.5f, Box.y + Box.height * 0.5f);
	}

	static Rect _dogClampBox(const Rect& Box, const Size& FrameSize)
	{
		return Box & Rect(0, 0, FrameSize.width, FrameSize.height);
	}

	// ---------- Thermal Saliency & Noise Filtering Helpers for IR (AI_Type == 3U) ----------
	static Mat _irDenoise(const Mat& gray, int kernelSize)
	{
		if (gray.empty() || kernelSize <= 1) return gray;
		// Median filtering rejects both bright and dark impulses in one pass.
		// Opening first can erase a small bright feature containing a dark impulse.
		CV_Assert(gray.type() == CV_8UC1);
		kernelSize = FindMin(kernelSize, 5);
		if (kernelSize % 2 == 0) ++kernelSize;
		Mat filtered;
		medianBlur(gray, filtered, kernelSize);
		return filtered;
	}

	static Mat _thermalSaliency(const Mat& gray, const Config_S& cfg,
		Mat* response = nullptr, double* usedThreshold = nullptr)
	{
		if (gray.empty()) return Mat();
		double adaptivethres, finalthres;
		Scalar meanval, stdval;
		Mat denoised, saliency, mask;
		Mat structuringelement;
		denoised = _irDenoise(gray, cfg.noisefloorkernal);
		// Match ClassicalDetector2's grayscale noise-floor suppression after
		// removing impulses. Median filtering alone leaves small clustered specks.
		if (cfg.noisefloorkernal > 1)
		{
			const Mat kernel = getStructuringElement(MORPH_ELLIPSE,
				Size(cfg.noisefloorkernal, cfg.noisefloorkernal));
			morphologyEx(denoised, denoised, MORPH_OPEN, kernel);
			morphologyEx(denoised, denoised, MORPH_CLOSE, kernel);
		}
		const int scale = FindMax(3, cfg.targetscale | 1);
		structuringelement = getStructuringElement(MORPH_ELLIPSE, Size(scale, scale));

		if (cfg.detectHotTarget)
		{
			morphologyEx(denoised, saliency, MORPH_TOPHAT, structuringelement);
		}
		else
		{
			morphologyEx(denoised, saliency, MORPH_BLACKHAT, structuringelement);
		}

		meanStdDev(saliency, meanval, stdval);
		adaptivethres = meanval[0] + cfg.saliencystdmultiplier * stdval[0];
		finalthres = FindMax(adaptivethres, cfg.saliencyminthreshold);
		if (response) *response = saliency;
		if (usedThreshold) *usedThreshold = finalthres;

		threshold(saliency, mask, finalthres, 255, THRESH_BINARY);

		return mask;
	}

	// Same binary-mask cleanup as cleanMask() in ClassicalDetector2.cpp.
	static void _cleanThermalMask(Mat& mask, const Config_S& cfg)
	{
		const Mat kernel = getStructuringElement(MORPH_ELLIPSE,
			Size(cfg.morphKernel, cfg.morphKernel));
		medianBlur(mask, mask, 3);
		morphologyEx(mask, mask, MORPH_OPEN, kernel, Point(-1, -1), cfg.openIterations);
		morphologyEx(mask, mask, MORPH_CLOSE, kernel, Point(-1, -1), cfg.closeIterations);
	}

	// Closing can bridge multiple specks and fill their gaps. Validate the
	// resulting proposal against actual thresholded thermal pixels, before
	// cleanup: at least half its support must belong to one connected region.
	// Two similarly sized hot lobes remain valid; many separate specks do not.
	static bool _hasCoherentThermalSupport(const Mat& support, const Rect& box)
	{
		const Mat region = support(box);
		const int pixels = countNonZero(region);
		if (pixels < 5 || pixels < 0.20 * box.area()) return false;
		Mat labels, stats, centroids;
		const int components = connectedComponentsWithStats(region, labels, stats, centroids, 8, CV_32S);
		int largest = 0;
		for (int i = 1; i < components; ++i)
			largest = FindMax(largest, stats.at<int>(i, CC_STAT_AREA));
		return largest * 2 >= pixels;
	}

	// Judge a thermal peak against its immediate surroundings, not the raw
	// brightness of the scene. Textured clouds can exceed the global threshold
	// while remaining statistically indistinguishable from their neighbourhood.
	static bool _hasLocalThermalContrast(const Mat& response, const Rect& box, double sigma)
	{
		const int pad = FindMax(10, FindMax(box.width, box.height) / 2);
		const Rect outer = Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad)
			& Rect(0, 0, response.cols, response.rows);
		Mat ring(outer.size(), CV_8U, Scalar(255));
		ring(Rect(box.x - outer.x, box.y - outer.y, box.width, box.height)).setTo(0);
		if (countNonZero(ring) < 16) return false;
		Scalar mean, stddev;
		meanStdDev(response(outer), mean, stddev, ring);
		double peak = 0;
		minMaxLoc(response(box), nullptr, &peak);
		return peak > mean[0] + sigma * FindMax(1.0, stddev[0]);
	}

	// A confirmed IR track can use weaker local evidence than a new detection.
	// Search only its predicted neighbourhood; this mask never seeds new tracks
	// across the full frame. Flat/empty image regions produce no observation.
	static void _recoverThermalObservations(const Mat& response, double acquisitionThreshold,
		const vector<_DoGContinuityTrack_>& tracks, const Config_S& cfg,
		vector<struct _AIData_>& candidates)
	{
		for (const auto& track : tracks)
		{
			if (track.Hits < cfg.confirmationFrames || !track.OutputSelected) continue;
			const Point2f predicted = track.Centre + track.Velocity;
			const Rect& previous = track.Target.BoundingBox;
			const double gate = FindMax(6.0, 0.75 * FindMax(previous.width, previous.height));
			bool observed = false;
			for (const auto& candidate : candidates)
				if (norm(_dogBoxCentre(candidate.BoundingBox) - predicted) <= gate)
				{
					observed = true; break;
				}
			if (observed) continue;
			const int radius = cvCeil(gate) + FindMax(previous.width, previous.height);
			const Rect search = Rect(cvRound(predicted.x) - radius, cvRound(predicted.y) - radius,
				2 * radius + 1, 2 * radius + 1) & Rect(0, 0, response.cols, response.rows);
			if (search.empty()) continue;
			Mat mask;
			threshold(response(search), mask, FindMax(2.5, acquisitionThreshold * 0.5), 255, THRESH_BINARY);
			vector<vector<Point>> contours;
			findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
			Rect bestBox;
			double bestDistance = gate;
			for (const auto& contour : contours)
			{
				const double area = contourArea(contour);
				Rect box = boundingRect(contour);
				if (area < 2 || area > cfg.maxArea || box.width < 3 || box.height < 3 ||
					box.width > FindMax(12, previous.width * 3) ||
					box.height > FindMax(12, previous.height * 3) ||
					area / box.area() < 0.20 || box.x <= 0 || box.y <= 0 ||
					box.br().x >= search.width || box.br().y >= search.height) continue;
				box.x += search.x;
				box.y += search.y;
				if (!_hasLocalThermalContrast(response, box, IR_RECOVERY_CONTRAST)) continue;
				const double distance = norm(_dogBoxCentre(box) - predicted);
				if (distance < bestDistance) { bestDistance = distance; bestBox = box; }
			}
			if (bestBox.empty()) continue;
			// A tiny measured core should not collapse the previous footprint and
			// fail association solely because thresholding changed the blob size.
			const Point2f centre = _dogBoxCentre(bestBox);
			bestBox.width = FindMin(previous.width * 2, FindMax(bestBox.width, (previous.width + 1) / 2));
			bestBox.height = FindMin(previous.height * 2, FindMax(bestBox.height, (previous.height + 1) / 2));
			bestBox.x = cvRound(centre.x - bestBox.width * 0.5f);
			bestBox.y = cvRound(centre.y - bestBox.height * 0.5f);
			bestBox = _dogClampBox(bestBox, response.size());
			struct _AIData_ observation = {};
			observation.ClassID = track.Target.ClassID;
			observation.BoundingBox = bestBox;
			observation.CenterPoint = Point(cvRound(centre.x), cvRound(centre.y));
			observation.Confidance = FindMin(track.Target.Confidance, 0.65f);
			candidates.push_back(observation);
		}
	}
}

// Full-frame acquisition for targets too weak to seed a normal DoG track.
// Unlike ROI recovery, this also works when no tracks exist. Candidates need
// three consecutive observations; a single weak frame never creates a target.
vector<struct _AIData_> ClassicalDetector::acquireWeakTargets(const Mat& GrayFrame,
	const vector<struct _AIData_>& StrongCandidates, float& Threshold,
	int& ProposalCount, int& ConfirmedCount)
{
	vector<struct _AIData_> Result;
	if (AI_Type != 4U) return Result;
	Mat FloatGray, Fine, Coarse, Response, AbsResponse, Clipped, Mask;
	GrayFrame.convertTo(FloatGray, CV_32F);
	GaussianBlur(FloatGray, Fine, Size(0, 0), 1.5);
	GaussianBlur(FloatGray, Coarse, Size(0, 0), 3.5);
	subtract(Fine, Coarse, Response);
	absdiff(Response, Scalar(0), AbsResponse);
	// Clip strong edges before estimating background noise, so overlays do not
	// raise the weak-target threshold across an otherwise smooth sky.
	cv::min(AbsResponse, 3.0, Clipped);
	Scalar Mean, Stddev;
	meanStdDev(Clipped, Mean, Stddev);
	Threshold = static_cast<float>(clamp(Mean[0] + 2.0 * Stddev[0],
		static_cast<double>(Config.MIN_ACQUISITION_THRESHOLD),
		static_cast<double>(Config.MAX_ACQUISITION_THRESHOLD)));
	Mask = blobMask(Response, Threshold);
	const Mat Kernel = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
	morphologyEx(Mask, Mask, MORPH_OPEN, Kernel);
	morphologyEx(Mask, Mask, MORPH_CLOSE, Kernel);
	vector<vector<Point>> Contours;
	findContours(Mask, Contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
	vector<struct _AIData_> Proposals;
	for (const auto& Contour : Contours)
	{
		const double Area = contourArea(Contour);
		const Rect Box = boundingRect(Contour);
		// Restrict weak acquisition to compact blobs. Broad cloud structures,
		// thin edges and frame-boundary artifacts should not seed tracks.
		if (Area < 2.0 || Area > GrayFrame.total() * 0.001 ||
			Box.width < 3 || Box.height < 3 ||
			Box.width > Config.MAX_ACQUISITION_DIAMETER || Box.height > Config.MAX_ACQUISITION_DIAMETER ||
			Box.x <= 1 || Box.y <= 1 || Box.br().x >= GrayFrame.cols - 1 || Box.br().y >= GrayFrame.rows - 1 ||
			Box.y > GrayFrame.rows * Config.MAX_VERTICAL_POSITION) continue;
		const double Aspect = static_cast<double>(Box.width) / Box.height;
		if (Aspect < 0.25 || Aspect > 4.0 || Area / Box.area() < 0.20) continue;
		bool AlreadyDetected = false;
		for (const auto& Strong : StrongCandidates)
			if (rectIOU(Box, Strong.BoundingBox) > 0.18f ||
				norm(_dogBoxCentre(Box) - _dogBoxCentre(Strong.BoundingBox)) <= 3.0)
			{
				AlreadyDetected = true; break;
			}
		if (AlreadyDetected) continue;
		double Peak = 0.0;
		minMaxLoc(AbsResponse(Box), nullptr, &Peak);
		struct _AIData_ Proposal = {};
		Proposal.BoundingBox = Box;
		Proposal.CenterPoint = Point(Box.x + Box.width / 2, Box.y + Box.height / 2);
		Proposal.Confidance = static_cast<float>(FindMin(0.45 + 0.01 * Peak, 0.55));
		Proposals.push_back(Proposal);
	}
	std::sort(Proposals.begin(), Proposals.end(), [](const struct _AIData_& A, const struct _AIData_& B)
		{ return A.Confidance > B.Confidance; });
	// Bound work and memory in highly textured scenes.
	if (Proposals.size() > 256) Proposals.resize(256);
	ProposalCount = static_cast<int>(Proposals.size());
	auto& Pending = DoGContinuityStates[this].PendingAcquisition;
	struct Pair { double Distance; size_t Current, Previous; };
	vector<Pair> Pairs;
	for (size_t c = 0; c < Proposals.size(); ++c)
		for (size_t p = 0; p < Pending.size(); ++p)
		{
			const Rect& OldBox = Pending[p].Target.BoundingBox;
			const double Ratio = static_cast<double>(Proposals[c].BoundingBox.area()) / FindMax(1, OldBox.area());
			const double Distance = norm(_dogBoxCentre(Proposals[c].BoundingBox) -
				(_dogBoxCentre(OldBox) + Pending[p].Velocity));
			const double Gate = FindMax(6.0, static_cast<double>(FindMax(OldBox.width, OldBox.height)));
			if (Ratio >= 0.33 && Ratio <= 3.0 && Distance <= Gate) Pairs.push_back({ Distance, c, p });
		}
	std::sort(Pairs.begin(), Pairs.end(), [](const Pair& A, const Pair& B)
		{ return A.Distance < B.Distance; });
	vector<int> Assignment(Proposals.size(), -1);
	vector<bool> Used(Pending.size(), false);
	for (const auto& Pair : Pairs)
		if (Assignment[Pair.Current] < 0 && !Used[Pair.Previous])
		{
			Assignment[Pair.Current] = static_cast<int>(Pair.Previous); Used[Pair.Previous] = true;
		}
	vector<_DoGAcquisitionCandidate_> Updated;
	for (size_t c = 0; c < Proposals.size(); ++c)
	{
		_DoGAcquisitionCandidate_ Candidate;
		Candidate.Target = Proposals[c];
		if (Assignment[c] >= 0)
		{
			const auto& Previous = Pending[Assignment[c]];
			Candidate.Hits = FindMin(Previous.Hits + 1, Config.ACQUISITION_CONFIRM_FRAMES);
			Candidate.Velocity = 0.5f * Previous.Velocity + 0.5f *
				(_dogBoxCentre(Candidate.Target.BoundingBox) - _dogBoxCentre(Previous.Target.BoundingBox));
		}
		if (Candidate.Hits >= Config.ACQUISITION_CONFIRM_FRAMES) Result.push_back(Candidate.Target);
		Updated.push_back(Candidate);
	}
	Pending.swap(Updated); // A missing observation resets confirmation.
	ConfirmedCount = static_cast<int>(Result.size());
	return Result;
}

// ---------- Adaptive DoG Response Threshold ----------
float ClassicalDetector::adaptiveResponseThreshold(const Mat& Response)
{
	Mat AbsResponse;
	double RawThreshold;
	Scalar MeanVal, StdDevVal;

	if (Config.DOG_THRESHOLD > 0.0f)
	{
		return Config.DOG_THRESHOLD;
	}

	absdiff(Response, Scalar(0), AbsResponse);
	meanStdDev(AbsResponse, MeanVal, StdDevVal);

	RawThreshold = MeanVal[0] + Config.DOG_STDDEV_FACTOR * StdDevVal[0];
	return static_cast<float>(clamp(RawThreshold, static_cast<double>(Config.MIN_DOG_THRESHOLD), static_cast<double>(Config.MAX_DOG_THRESHOLD)));
}

// ---------- Create Positive/Negative DoG Blob Mask ----------
Mat ClassicalDetector::blobMask(const Mat& Response, float Threshold)
{
	Mat OutMask;
	Mat NegResponse;
	Mat PosClip, NegClip;
	Mat PosMask, NegMask;

	max(Response, 0, PosClip);
	compare(PosClip, Threshold, PosMask, CMP_GT);

	NegResponse = -Response;
	max(NegResponse, 0, NegClip);
	compare(NegClip, Threshold, NegMask, CMP_GT);

	bitwise_or(PosMask, NegMask, OutMask);
	return OutMask;
}

// ---------- Clean DoG Mask ----------
void ClassicalDetector::cleanupMask(Mat& Mask)
{
	Mat Kernel;
	Int32_t MinDim, KernelSize;

	if (Mask.empty())
	{
		return;
	}

	MinDim = FindMax(1, FindMin(Mask.cols, Mask.rows));
	KernelSize = (MinDim >= 720) ? 5 : 3;
	Kernel = getStructuringElement(MORPH_ELLIPSE, Size(KernelSize, KernelSize));

	morphologyEx(Mask, Mask, MORPH_OPEN, Kernel);
	morphologyEx(Mask, Mask, MORPH_CLOSE, Kernel);

	return;
}

// ---------- Centre Prior For Candidate Ranking ----------
double ClassicalDetector::priorWeight(const Rect& Box, Size ImageSize)
{
	double DX, DY, MaxDist;

	DX = (Box.x + Box.width * 0.5) - ImageSize.width * 0.5;
	DY = (Box.y + Box.height * 0.5) - ImageSize.height * 0.5;
	MaxDist = FindMax(1.0, hypot(ImageSize.width * 0.5, ImageSize.height * 0.5));

	return 0.75 + (1.0 - FindMin(hypot(DX, DY) / MaxDist, 1.0)) * 0.35;
}

// ---------- Rect IOU ----------
float ClassicalDetector::rectIOU(const Rect& A, const Rect& B)
{
	Int32_t X1, Y1, X2, Y2, W, H;
	float Inter, AreaA, AreaB, Uni;

	X1 = FindMax(A.x, B.x);
	Y1 = FindMax(A.y, B.y);
	X2 = FindMin(A.x + A.width, B.x + B.width);
	Y2 = FindMin(A.y + A.height, B.y + B.height);
	W = FindMax(0, X2 - X1);
	H = FindMax(0, Y2 - Y1);
	Inter = static_cast<float>(W * H);
	AreaA = static_cast<float>(A.width * A.height);
	AreaB = static_cast<float>(B.width * B.height);
	Uni = AreaA + AreaB - Inter + 1e-6f;

	return (Inter / Uni);
}

// ---------- Centre Distance ----------
float ClassicalDetector::centerDistance(const Rect& A, const Rect& B)
{
	Point2f CA(A.x + A.width * 0.5f, A.y + A.height * 0.5f);
	Point2f CB(B.x + B.width * 0.5f, B.y + B.height * 0.5f);

	return static_cast<float>(norm(CA - CB));
}

// ---------- Rect Centre ----------
Point2d ClassicalDetector::centerOf(const Rect& Box)
{
	return Point2d(Box.x + Box.width * 0.5, Box.y + Box.height * 0.5);
}

// ---------- Stationary Track ----------
bool ClassicalDetector::isStationaryTrack(const vector<Rect>& History)
{
	Point2d Centre;

	double MinCx, MaxCx, MinCy, MaxCy;
	Int32_t MinW, MaxW, MinH, MaxH;

	double FirstToLast;
	Point2d FirstCentre, LastCentre;

	bool SizeStable;
	bool PositionStable;

	if (History.size() < static_cast<size_t>(StationaryStableFrames))
	{
		return false;
	}

	MinCx = 1e30;
	MaxCx = -1e30;
	MinCy = 1e30;
	MaxCy = -1e30;
	MinW = 1000000000;
	MaxW = 0;
	MinH = 1000000000;
	MaxH = 0;

	for (const Rect& Box : History)
	{
		Centre = centerOf(Box);
		MinCx = FindMin(MinCx, Centre.x);
		MaxCx = FindMax(MaxCx, Centre.x);
		MinCy = FindMin(MinCy, Centre.y);
		MaxCy = FindMax(MaxCy, Centre.y);
		MinW = FindMin(MinW, Box.width);
		MaxW = FindMax(MaxW, Box.width);
		MinH = FindMin(MinH, Box.height);
		MaxH = FindMax(MaxH, Box.height);
	}

	FirstCentre = centerOf(History.front());
	LastCentre = centerOf(History.back());
	FirstToLast = hypot(LastCentre.x - FirstCentre.x, LastCentre.y - FirstCentre.y);

	PositionStable = FirstToLast <= StationaryPositionTolerance && (MaxCx - MinCx) <= StationaryPositionTolerance * 2.0 && (MaxCy - MinCy) <= StationaryPositionTolerance * 2.0;
	SizeStable = (MaxW - MinW) <= StationarySizeTolerance * 2 && (MaxH - MinH) <= StationarySizeTolerance * 2;

	return PositionStable && SizeStable;
}

// ---------- NMS ----------
vector<struct _AIData_> ClassicalDetector::applyNMS(vector<struct _AIData_>& Detections, float IOUThreshold)
{
	vector<struct _AIData_> Result;

	if (Detections.empty())
	{
		return {};
	}

	sort(Detections.begin(), Detections.end(), [](const struct _AIData_& A, const struct _AIData_& B)
		{ return A.Confidance > B.Confidance; });
	vector<bool> Suppressed(Detections.size(), false);

	for (size_t i = 0; i < Detections.size(); i++)
	{
		if (Suppressed[i])
		{
			continue;
		}

		Result.push_back(Detections[i]);
		for (size_t j = i + 1; j < Detections.size(); j++)
		{
			if (Suppressed[j])
			{
				continue;
			}

			if (rectIOU(Detections[i].BoundingBox, Detections[j].BoundingBox) > IOUThreshold)
			{
				Suppressed[j] = true;
			}
		}
	}

	return Result;
}

// ---------- Filter Stationary Targets ----------
vector<struct _AIData_> ClassicalDetector::filterStationaryTargets(const vector<struct _AIData_>& Detections)
{
	Rect CurrentBox;
	bool SizeReasonable, Stationary;
	Int32_t BestTrack, MaxSizeChange;
	double BestDistance, Distance, DynamicMatchDistance;

	struct _StationaryTrack_ NewTrack;
	vector<struct _AIData_> MovingDetections;

	MovingDetections.reserve(Detections.size());
	vector<bool> TrackUsed(StationaryTrackArr.size(), false);

	for (const auto& Detection : Detections)
	{
		CurrentBox = Detection.BoundingBox;
		BestTrack = -1;
		BestDistance = 1e30;

		for (size_t t = 0; t < StationaryTrackArr.size(); t++)
		{
			if (TrackUsed[t])
			{
				continue;
			}

			const Rect& PreviousBox = StationaryTrackArr[t].LastBox;
			Distance = centerDistance(PreviousBox, CurrentBox);
			DynamicMatchDistance = FindMax(StationaryMatchDistance, 0.35 * static_cast<double>(FindMax(PreviousBox.width, PreviousBox.height)));
			MaxSizeChange = FindMax(10, static_cast<Int32_t>(0.50 * FindMax(PreviousBox.width, PreviousBox.height)));
			SizeReasonable = abs(CurrentBox.width - PreviousBox.width) <= MaxSizeChange && abs(CurrentBox.height - PreviousBox.height) <= MaxSizeChange;

			if (SizeReasonable && Distance <= DynamicMatchDistance && Distance < BestDistance)
			{
				BestDistance = Distance;
				BestTrack = static_cast<Int32_t>(t);
			}
		}

		Stationary = false;
		if (BestTrack >= 0)
		{
			struct _StationaryTrack_& Track = StationaryTrackArr[BestTrack];
			TrackUsed[BestTrack] = true;
			Track.MissedFrames = 0;
			Track.LastBox = CurrentBox;
			Track.History.push_back(CurrentBox);

			if (Track.History.size() > static_cast<size_t>(StationaryStableFrames))
			{
				Track.History.erase(Track.History.begin());
			}

			Stationary = isStationaryTrack(Track.History);
			if (Stationary == true && Track.Stationary == false)
			{
				cerr << "Suppress : Ny:" << Detection.CenterPoint.x << " Nz:" << Detection.CenterPoint.y << " stationary targets" << endl
					<< flush;
			}
			Track.Stationary = Stationary;
		}
		else
		{
			NewTrack.LastBox = CurrentBox;
			NewTrack.History.push_back(CurrentBox);
			StationaryTrackArr.push_back(NewTrack);
			TrackUsed.push_back(true);
		}

		if (Stationary == false)
		{
			MovingDetections.push_back(Detection);
		}
	}

	for (size_t t = 0; t < StationaryTrackArr.size(); t++)
	{
		if (TrackUsed[t] == false)
		{
			StationaryTrackArr[t].MissedFrames++;
		}
	}

	for (size_t t = StationaryTrackArr.size(); t-- > 0;)
	{
		if (StationaryTrackArr[t].MissedFrames > StationaryMaxMissedFrames)
		{
			StationaryTrackArr.erase(StationaryTrackArr.begin() + static_cast<long>(t));
		}
	}

	return MovingDetections;
}

// ---------- Filter Exact Repeated Coordinates ----------
vector<struct _AIData_> ClassicalDetector::filterRepeatedCoordinates(const vector<struct _AIData_>& Detections)
{
	vector<struct _AIData_> KeptDetections;
	Int32_t X, Y, MatchedTrack, Consecutive;

	RepeatedFrameNumber++;
	for (auto& Track : RepeatedCoordinateTrackArr)
	{
		Track.SeenThisFrame = false;
	}

	KeptDetections.reserve(Detections.size());

	for (const auto& Detection : Detections)
	{
		X = Detection.CenterPoint.x;
		Y = Detection.CenterPoint.y;
		MatchedTrack = -1;

		for (size_t t = 0; t < RepeatedCoordinateTrackArr.size(); t++)
		{
			if (RepeatedCoordinateTrackArr[t].SeenThisFrame == false && RepeatedCoordinateTrackArr[t].X == X && RepeatedCoordinateTrackArr[t].Y == Y)
			{
				MatchedTrack = static_cast<Int32_t>(t);
				break;
			}
		}

		Consecutive = 1;
		if (MatchedTrack >= 0)
		{
			struct _RepeatedCoordinateTrack_& Track = RepeatedCoordinateTrackArr[MatchedTrack];
			if (Track.LastSeenFrame == RepeatedFrameNumber - 1)
			{
				Track.ConsecutiveFrames++;
			}
			else
			{
				Track.ConsecutiveFrames = 1;
			}

			Track.LastSeenFrame = RepeatedFrameNumber;
			Track.SeenThisFrame = true;
			Consecutive = Track.ConsecutiveFrames;
		}
		else
		{
			struct _RepeatedCoordinateTrack_ NewTrack;
			NewTrack.X = X;
			NewTrack.Y = Y;
			NewTrack.ConsecutiveFrames = 1;
			NewTrack.LastSeenFrame = RepeatedFrameNumber;
			NewTrack.SeenThisFrame = true;
			RepeatedCoordinateTrackArr.push_back(NewTrack);
		}

		if (Consecutive < StaticCoordFrames)
		{
			KeptDetections.push_back(Detection);
		}
		else if (Consecutive == StaticCoordFrames)
		{
			cerr << "Suppress : Ny:" << X << " Nz:" << Y << " Consecutive " << Consecutive << " frames" << endl
				<< flush;
		}
	}

	for (size_t t = RepeatedCoordinateTrackArr.size(); t-- > 0;)
	{
		if (RepeatedCoordinateTrackArr[t].SeenThisFrame == false)
		{
			RepeatedCoordinateTrackArr.erase(RepeatedCoordinateTrackArr.begin() + static_cast<long>(t));
		}
	}

	return KeptDetections;
}

// ---------- Select Observations Before Predictions ----------
void ClassicalDetector::selectNearestCentreTargets(Size FrameSize, size_t ObservedCount)
{
	struct _RankedTarget_
	{
		bool Predicted;
		double Distance;
		size_t Index;
	};

	Int32_t KeepCount;
	double DX, DY;
	vector<struct _RankedTarget_> RankedTargets;

	if (TargetDataArr.empty())
	{
		return;
	}

	KeepCount = FindMin(FindMax(1U, TargetLimit), TargetDataArr.size());
	Point2d FrameCentre(FrameSize.width * 0.5, FrameSize.height * 0.5);

	RankedTargets.reserve(TargetDataArr.size());

	for (size_t i = 0; i < TargetDataArr.size(); i++)
	{
		DX = static_cast<double>(TargetDataArr[i].CenterPoint.x) - FrameCentre.x;
		DY = static_cast<double>(TargetDataArr[i].CenterPoint.y) - FrameCentre.y;
		RankedTargets.push_back({ i >= ObservedCount, hypot(DX, DY), i });
	}

	sort(RankedTargets.begin(), RankedTargets.end(), [](const struct _RankedTarget_& A, const struct _RankedTarget_& B)
		{
			if (A.Predicted != B.Predicted) return !A.Predicted;
			if (A.Distance != B.Distance)
			{
				return A.Distance < B.Distance;
			}
			return A.Index < B.Index; });

	vector<struct _AIData_> SelectedTargets;
	SelectedTargets.reserve(KeepCount);
	for (Int32_t i = 0; i < KeepCount; i++)
	{
		SelectedTargets.push_back(TargetDataArr[RankedTargets[i].Index]);
	}

	TargetDataArr = SelectedTargets;
	LastCentreTargetArr = SelectedTargets;
	CentreMissedFrames = 0;
}

// ---------- Hold Previous Centre Targets For Short Detector Misses ----------
bool ClassicalDetector::appendCentreHoldTargets(Size FrameSize)
{
	if (LastCentreTargetArr.empty() || CentreMissedFrames >= CentreHoldMaxFrames)
	{
		if (!LastCentreTargetArr.empty())
		{
			CentreMissedFrames++;
		}
		return false;
	}

	CentreMissedFrames++;
	TargetDataArr.insert(TargetDataArr.end(), LastCentreTargetArr.begin(), LastCentreTargetArr.end());
	return !TargetDataArr.empty();
}

// ---------- Draw Corner Style Bounding Box ----------
void ClassicalDetector::drawCornerBox(Mat& VideoFrame, const Rect& Box, const Scalar& Color, Int32_t Thickness, Int32_t CornerLength)
{
	Int32_t X1, Y1, X2, Y2, LenX, LenY;

	if (VideoFrame.empty() || Box.width <= 0 || Box.height <= 0)
	{
		return;
	}

	X1 = Box.x;
	Y1 = Box.y;
	X2 = Box.x + Box.width - 1;
	Y2 = Box.y + Box.height - 1;
	LenX = FindMax(1, FindMin(CornerLength, Box.width / 3));
	LenY = FindMax(1, FindMin(CornerLength, Box.height / 3));

	line(VideoFrame, Point(X1, Y1), Point(X1 + LenX, Y1), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X1, Y1), Point(X1, Y1 + LenY), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X2, Y1), Point(X2 - LenX, Y1), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X2, Y1), Point(X2, Y1 + LenY), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X1, Y2), Point(X1 + LenX, Y2), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X1, Y2), Point(X1, Y2 - LenY), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X2, Y2), Point(X2 - LenX, Y2), Color, Thickness, LINE_AA);
	line(VideoFrame, Point(X2, Y2), Point(X2, Y2 - LenY), Color, Thickness, LINE_AA);

	return;
}

// ---------- Draw Boxes And Fill Target Data ----------
void ClassicalDetector::drawBoxes(Mat& VideoFrame)
{
	Rect SafeBox;
	UInt16_t TgtCnt = 0;
	Point FrameCentre(VideoFrame.cols / 2, VideoFrame.rows / 2);

	Size TextSize;
	string Label;
	Int32_t LabelX, LabelY, Baseline;

	if (VideoFrame.empty())
	{
		TgtData.TgtDataStruct.Header[0] = AI_ID;
		TgtData.TgtDataStruct.Header[1] = C4I_ID;
		TgtData.TgtDataStruct.Header[2] = TgtDataCmd;
		TgtData.TgtDataStruct.AIType = AI_Type;
		TgtData.TgtDataStruct.CheckSum = 0x00;
		TgtData.TgtDataStruct.SaveStatus = SaveVideo | AutoSaveVideo;
		TgtData.TgtDataStruct.TargetLimit = TargetLimit;
		TgtData.TgtDataStruct.TargetCnt = 0;
		TgtData.TgtDataStruct.DataLen = 0x05;
		TgtData.Buffer[TgtData.TgtDataStruct.DataLen + 0x05] = 0x00;
		return;
	}

	for (auto& Target : TargetDataArr)
	{
		SafeBox = Target.BoundingBox & Rect(0, 0, VideoFrame.cols, VideoFrame.rows);
		if (SafeBox.width <= 0 || SafeBox.height <= 0)
		{
			continue;
		}

		Target.BoundingBox = SafeBox;
		Target.CenterPoint = Point(SafeBox.x + SafeBox.width / 2, SafeBox.y + SafeBox.height / 2);

		int Missed = 0;
		const char* Source = "dog";
		const char* Reason = "observed";
		const auto State = DoGContinuityStates.find(this);
		if (State != DoGContinuityStates.end())
			for (const auto& Track : State->second.Tracks)
				if (Track.Target.TrackID == Target.TrackID)
				{
					Missed = Track.MissedFrames;
					Source = Missed > 0 ? "predicted" : (Track.WeakAcquired ? "acquire" : (Track.BlurRecovered ? "blur" : "dog"));
					Reason = Missed > 0 ? (Track.Merged ? "merged" : "miss") : "observed";
					break;
				}
		drawCornerBox(VideoFrame, Target.BoundingBox, Missed > 0 ? Scalar(0, 165, 255) : Scalar(0, 0, 255), 1, 25);

		Baseline = 0;
		Label = string(Missed > 0 ? "Pred " : "Tgt ") + " (" + to_string(Target.CenterPoint.x - VideoFrame.cols / 2) + ", " + to_string(Target.CenterPoint.y - VideoFrame.rows / 2) + ")";

		TextSize = getTextSize(Label, FONT_HERSHEY_SIMPLEX, LabelScale, 1, &Baseline);
		LabelX = clamp(Target.BoundingBox.x, 0, FindMax(0, VideoFrame.cols - TextSize.width - 2));
		LabelY = (Target.BoundingBox.y - 5 > TextSize.height) ? Target.BoundingBox.y - 5 : FindMin(VideoFrame.rows - 2, Target.BoundingBox.y + Target.BoundingBox.height + TextSize.height + 4);

		putText(VideoFrame, Label, Point(LabelX, LabelY), FONT_HERSHEY_SIMPLEX, LabelScale, Scalar(255, 255, 255), 1);
		line(VideoFrame, FrameCentre, Target.CenterPoint, Scalar(255, 255, 255), 1, LINE_AA);

		cerr << VideoLabel << " : Ny:" << (Target.CenterPoint.x - VideoFrame.cols / 2) << " Nz:" << (Target.CenterPoint.y - VideoFrame.rows / 2) << " W:" << Target.BoundingBox.width << " H:" << Target.BoundingBox.height << " Conf:" << (UInt32_t)(Target.Confidance * 100) << "%" << endl << flush;

		TargetData.ClassID = Target.ClassID;
		TargetData.TrackID = Target.TrackID;
		TargetData.Ny = Target.CenterPoint.x - VideoFrame.cols / 2;
		TargetData.Nz = Target.CenterPoint.y - VideoFrame.rows / 2;
		TargetData.Width = Target.BoundingBox.width;
		TargetData.Height = Target.BoundingBox.height;
		TargetData.Confidance = Target.Confidance * 100;

		if (TgtCnt < 5000)
		{
			TgtData.TgtDataStruct.TgtData[TgtCnt] = TargetData;
			TgtCnt++;
		}
	}

	TgtData.TgtDataStruct.Header[0] = AI_ID;
	TgtData.TgtDataStruct.Header[1] = C4I_ID;
	TgtData.TgtDataStruct.Header[2] = TgtDataCmd;
	TgtData.TgtDataStruct.AIType = AI_Type;
	TgtData.TgtDataStruct.CheckSum = 0x00;
	TgtData.TgtDataStruct.SaveStatus = SaveVideo | AutoSaveVideo;
	TgtData.TgtDataStruct.TargetLimit = TargetLimit;
	TgtData.TgtDataStruct.TargetCnt = TgtCnt;
	TgtData.TgtDataStruct.DataLen = 0x05 + (TgtCnt * sizeof(struct _TargetData_));
	TgtData.Buffer[TgtData.TgtDataStruct.DataLen + 0x05] = 0x00;

	return;
}

// ---------- Constructor ----------
ClassicalDetector::ClassicalDetector(string Label)
{
	StaticCoordFrames = 10;

	MaxMissedFrames = 15;
	StationaryStableFrames = 6;
	StationarySizeTolerance = 4;
	StationaryMaxMissedFrames = 2;
	CentreHoldMaxFrames = 3;
	CentreMissedFrames = 0;
	RepeatedFrameNumber = 0;
	StationaryPositionTolerance = 3.0;
	StationaryMatchDistance = 12.0;
	VideoLabel = Label;
	LabelScale = 0.45F;

	return;
}

// ---------- Destructor ----------
ClassicalDetector::~ClassicalDetector(void)
{
	DoGContinuityStates.erase(this);
	TargetDataArr.clear();
	TrackArr.clear();

	return;
}

// ---------- Object Detection ----------
void ClassicalDetector::Detector(Mat& VideoFrame)
{
	struct _AIData_ DetectData;
	vector<vector<Point>> Contours;
	vector<struct _AIData_> Candidates;
	vector<struct _AIData_> Rejected;
	vector<Rect> RecoveredBoxes;
	vector<Rect> AcquiredBoxes;

	float DogThreshold = 0.0f;
	size_t RawCount = 0, SuppressedCount = 0;
	int BlurRegions = 0;
	int AcquisitionProposals = 0, AcquisitionConfirmed = 0;
	float AcquisitionThreshold = 0.0f;
	double DogMean, DogNorm, Score;
	double Aspect, Extent, RelativeArea;
	double FrameArea, MinArea, MaxAreaPercent, Area;

	Rect Box;
	Mat DetectorFrame;
	Mat GrayFrame;
	Mat CombinedMask;
	Mat ThermalResponse;
	Mat ThermalSupport;
	double ThermalThreshold = 0;
	// Use the same native-pixel scales and thresholds as ClassicalDetector2.
	const Config_S IRConfig;

	double DetectorScaleX = 1.0;
	double DetectorScaleY = 1.0;

	TargetDataArr.clear();

	// ============================================================
	// Validate Incoming Frame
	// ============================================================
	if (VideoFrame.empty() || VideoFrame.cols <= 0 || VideoFrame.rows <= 0 || VideoFrame.data == nullptr)
	{
		cerr << "[ClassicalDetector][" << VideoLabel << "] Invalid/Empty input frame." << " Size=" << VideoFrame.cols << "x" << VideoFrame.rows << endl
			<< flush;

		LastCentreTargetArr.clear();
		CentreMissedFrames = 0;
		DoGContinuityStates.erase(this);

		drawBoxes(VideoFrame);
		return;
	}

	// ============================================================
	// Prepare Classical Detector Working Frame
	// ============================================================

	if (AI_Type == 4U && VideoFrame.cols > 640)
	{
		const int DetectorWidth = 640;
		const int DetectorHeight = cvRound(static_cast<double>(VideoFrame.rows) * static_cast<double>(DetectorWidth) / static_cast<double>(VideoFrame.cols));

		resize(VideoFrame, DetectorFrame, Size(DetectorWidth, DetectorHeight), 0.0, 0.0, INTER_AREA);

		DetectorScaleX = static_cast<double>(VideoFrame.cols) / static_cast<double>(DetectorFrame.cols);
		DetectorScaleY = static_cast<double>(VideoFrame.rows) / static_cast<double>(DetectorFrame.rows);
	}
	else
	{
		DetectorFrame = VideoFrame;
	}

	int channels = DetectorFrame.channels();

	if (channels == 1)
	{
		DetectorFrame.copyTo(GrayFrame);
	}
	else if (channels == 3)
	{
		cvtColor(DetectorFrame, GrayFrame, COLOR_BGR2GRAY);
	}
	else if (channels == 4)
	{
		cvtColor(DetectorFrame, GrayFrame, COLOR_BGRA2GRAY);
	}
	else
	{
		cerr << "[ClassicalDetector][" << VideoLabel << "] Unexpected channel count: " << channels << endl
			<< flush;

		LastCentreTargetArr.clear();
		CentreMissedFrames = 0;
		DoGContinuityStates.erase(this);
		return;
	}

	if (GrayFrame.empty())
	{
		cerr << "[ClassicalDetector][" << VideoLabel << "] GrayFrame is empty." << endl
			<< flush;

		LastCentreTargetArr.clear();
		CentreMissedFrames = 0;
		DoGContinuityStates.erase(this);
		return;
	}

	// Predictions and their coordinates must not survive a resolution change.
	auto& BlurState = DoGContinuityStates[this];
	if (BlurState.FrameSize != VideoFrame.size())
	{
		BlurState.Tracks.clear();
		BlurState.PendingAcquisition.clear();
		StationaryTrackArr.clear();
		RepeatedCoordinateTrackArr.clear();
		LastCentreTargetArr.clear();
		CentreMissedFrames = 0;
		BlurState.FrameSize = VideoFrame.size();
	}

	// ============================================================
	// Mask Generation: Branching by AI_Type (3U = IR Saliency, 4U = EO DoG)
	// ============================================================
	Mat DogConf = Mat::zeros(GrayFrame.size(), CV_64F);
	Mat AddedBlurMask = Mat::zeros(GrayFrame.size(), CV_8U);
	Mat SharpMask = Mat::ones(GrayFrame.size(), CV_8U) * 255;

	if (AI_Type == 3U)
	{
		// Follow the reference detector: native resolution, default thermal
		// scale/threshold, then cleanup of both thermal and final masks.
		CombinedMask = _thermalSaliency(GrayFrame, IRConfig, &ThermalResponse, &ThermalThreshold);
		ThermalSupport = CombinedMask.clone();
		_cleanThermalMask(CombinedMask, IRConfig);
		_cleanThermalMask(CombinedMask, IRConfig);
		GrayFrame.convertTo(DogConf, CV_64F);
		DogThreshold = static_cast<float>(IRConfig.saliencyminthreshold);
	}
	else
	{
		// Dual-Scale Difference of Gaussian (AI_Type == 4U)
		Mat G1A, G2A, DogA;
		Mat G1B, G2B, DogB;
		Mat DogA32, DogB32;
		Mat AbsA, AbsB;
		Mat MaskA, MaskB;

		GaussianBlur(GrayFrame, G1A, Size(3, 3), 0.8);
		GaussianBlur(GrayFrame, G2A, Size(7, 7), 2.0);
		subtract(G1A, G2A, DogA, noArray(), CV_16S);

		GaussianBlur(GrayFrame, G1B, Size(5, 5), 1.5);
		GaussianBlur(GrayFrame, G2B, Size(11, 11), 3.5);
		subtract(G1B, G2B, DogB, noArray(), CV_16S);

		DogA.convertTo(DogA32, CV_32F);
		DogB.convertTo(DogB32, CV_32F);

		absdiff(DogA32, Scalar(0), AbsA);
		absdiff(DogB32, Scalar(0), AbsB);
		max(AbsA, AbsB, DogConf);

		DogThreshold = adaptiveResponseThreshold(DogConf);
		MaskA = blobMask(DogA32, DogThreshold);
		MaskB = blobMask(DogB32, DogThreshold);
		bitwise_or(MaskA, MaskB, CombinedMask);

		SharpMask = CombinedMask.clone();
		cleanupMask(SharpMask);
		vector<vector<Point>> SharpContours;
		findContours(SharpMask.clone(), SharpContours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

		for (const auto& Track : BlurState.Tracks)
		{
			if (Track.Hits < 2 || !Track.OutputSelected) continue;
			Point2f Centre = Track.Centre + Track.Velocity;
			const int RadiusX = cvRound(FindMax(24.0, 2.0 * Track.Target.BoundingBox.width) / DetectorScaleX);
			const int RadiusY = cvRound(FindMax(24.0, 2.0 * Track.Target.BoundingBox.height) / DetectorScaleY);
			Rect Search(cvRound(Centre.x / DetectorScaleX) - RadiusX,
				cvRound(Centre.y / DetectorScaleY) - RadiusY, 2 * RadiusX + 1, 2 * RadiusY + 1);
			Search &= Rect(0, 0, GrayFrame.cols, GrayFrame.rows);
			if (Search.empty()) continue;
			const Point2f Predicted(Centre.x / DetectorScaleX, Centre.y / DetectorScaleY);
			const double SupportGate = FindMax(3.0, 0.5 * FindMax(
				Track.Target.BoundingBox.width / DetectorScaleX, Track.Target.BoundingBox.height / DetectorScaleY));
			bool HasTargetResponse = false;
			for (const auto& Contour : SharpContours)
			{
				if (contourArea(Contour) <= FindMax(static_cast<double>(Config.MIN_CONTOUR_AREA),
					GrayFrame.total() * Config.MIN_AREA_FRAC)) continue;
				const Rect SupportBox = boundingRect(Contour);
				if (norm(_dogBoxCentre(SupportBox) - Predicted) <= SupportGate)
				{
					HasTargetResponse = true; break;
				}
			}
			if (HasTargetResponse) continue;
			Rect Padded(Search.x - 18, Search.y - 18, Search.width + 36, Search.height + 36);
			Padded &= Rect(0, 0, GrayFrame.cols, GrayFrame.rows);
			Rect Inner(Search.x - Padded.x, Search.y - Padded.y, Search.width, Search.height);
			Mat FloatGray, Fine, Coarse, Response, AbsResponse, BlurMask;
			GrayFrame(Padded).convertTo(FloatGray, CV_32F);
			GaussianBlur(FloatGray, Fine, Size(0, 0), 3.0);
			GaussianBlur(FloatGray, Coarse, Size(0, 0), 6.0);
			subtract(Fine, Coarse, Response);
			const float BlurThreshold = FindMax(2.0f, 0.5f * adaptiveResponseThreshold(Response));
			BlurMask = blobMask(Response(Inner), BlurThreshold);
			bitwise_or(CombinedMask(Search), BlurMask, CombinedMask(Search));
			bitwise_or(AddedBlurMask(Search), BlurMask, AddedBlurMask(Search));
			absdiff(Response(Inner), Scalar(0), AbsResponse);
			Mat ConfidenceROI = DogConf(Search);
			cv::max(ConfidenceROI, AbsResponse, ConfidenceROI);
			++BlurRegions;
		}
	}

	if (AI_Type != 3U) cleanupMask(CombinedMask);
	if (DisplayFrame)
	{
		imshow("CombinedMask", CombinedMask);
	}

	findContours(CombinedMask, Contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

	FrameArea = FindMax(1.0, static_cast<double>(GrayFrame.cols) * GrayFrame.rows);
	MinArea = AI_Type == 3U ? IRConfig.minArea :
		FindMax(static_cast<double>(Config.MIN_CONTOUR_AREA), FrameArea * Config.MIN_AREA_FRAC);

	MaxAreaPercent = Config.MAX_AREA_FRAC * 100.0;

	for (auto& Contour : Contours)
	{
		Area = contourArea(Contour);

		if (Area <= MinArea)
		{
			continue;
		}

		Box = boundingRect(Contour);
		if (AI_Type == 3U)
		{
			if (!_hasCoherentThermalSupport(ThermalSupport, Box)) continue;
			double RequiredContrast = IR_ACQUISITION_CONTRAST;
			for (const auto& Track : BlurState.Tracks)
			{
				if (Track.Hits < IRConfig.confirmationFrames) continue;
				const Rect& Previous = Track.Target.BoundingBox;
				const double Gate = FindMax(6.0, 0.75 * FindMax(Previous.width, Previous.height));
				const double Ratio = static_cast<double>(Box.area()) / FindMax(1, Previous.area());
				if (Ratio >= 0.10 && Ratio <= 10.0 &&
					norm(_dogBoxCentre(Box) - (Track.Centre + Track.Velocity)) <= Gate)
				{
					// Apply the same contrast hysteresis to strong-mask observations
					// as local recovery, so crossing the acquisition gate cannot
					// replace an established identity with a tentative one.
					RequiredContrast = IR_RECOVERY_CONTRAST;
					break;
				}
			}
			if (!_hasLocalThermalContrast(ThermalResponse, Box, RequiredContrast)) continue;
			// Match the reference's size and shape rejection of noise blobs.
			if (Area > IRConfig.maxArea || Box.width < IRConfig.minWidth ||
				Box.width > IRConfig.maxWidth || Box.height < IRConfig.minHeight ||
				Box.height > IRConfig.maxHeight) continue;
			const double perimeter = arcLength(Contour, true);
			vector<Point> hull;
			convexHull(Contour, hull);
			const double hullArea = contourArea(hull);
			if (perimeter <= 0 || hullArea <= 0 ||
				4.0 * CV_PI * Area / (perimeter * perimeter) < IRConfig.mincir ||
				Area / hullArea < IRConfig.minSolidity) continue;
			const double ratio = static_cast<double>(Box.width) / Box.height;
			if (ratio < IRConfig.minAspect || ratio > IRConfig.maxAspect) continue;
		}

		if (Box.width <= 0 || Box.height <= 0)
		{
			continue;
		}

		if (Box.x < 0 || Box.y < 0 || Box.x + Box.width > GrayFrame.cols || Box.y + Box.height > GrayFrame.rows)
		{
			continue;
		}

		if (Box.y > GrayFrame.rows * Config.MAX_VERTICAL_POSITION)
		{
			continue;
		}

		Aspect = static_cast<double>(Box.width) / Box.height;
		Extent = Area / (Box.width * Box.height);
		RelativeArea = (Area / FrameArea) * 100.0;

		if (!(Config.MIN_ASPECT < Aspect &&
			Aspect < Config.MAX_ASPECT &&
			Extent > Config.MIN_EXTENT &&
			RelativeArea < MaxAreaPercent))
		{
			continue;
		}

		DogMean = mean(DogConf(Box))[0];
		DogNorm = FindMin(DogMean / 50.0, 1.0);
		Score = DogNorm * priorWeight(Box, GrayFrame.size());

		DetectData.ClassID = 0;
		DetectData.TrackID = 0;
		DetectData.Confidance = static_cast<float>(clamp(0.40 + (Score * 0.55), 0.0, 0.99));

		DetectData.BoundingBox = Box;
		DetectData.CenterPoint = Point(Box.x + Box.width / 2, Box.y + Box.height / 2);

		if (AI_Type == 4U && countNonZero(AddedBlurMask(Box)) > 0 && countNonZero(SharpMask(Box)) < 5)
		{
			Rect FullBox(cvRound(Box.x * DetectorScaleX), cvRound(Box.y * DetectorScaleY),
				cvRound(Box.width * DetectorScaleX), cvRound(Box.height * DetectorScaleY));
			RecoveredBoxes.push_back(FullBox);
		}
		Candidates.push_back(DetectData);
	}

	if (AI_Type == 3U)
		_recoverThermalObservations(ThermalResponse, ThermalThreshold, BlurState.Tracks, IRConfig, Candidates);
	const auto WeakCandidates = (AI_Type == 4U) ? acquireWeakTargets(GrayFrame, Candidates,
		AcquisitionThreshold, AcquisitionProposals, AcquisitionConfirmed) : vector<struct _AIData_>();
	for (const auto& Weak : WeakCandidates)
	{
		const Rect& B = Weak.BoundingBox;
		AcquiredBoxes.push_back(Rect(cvRound(B.x * DetectorScaleX), cvRound(B.y * DetectorScaleY),
			cvRound(B.width * DetectorScaleX), cvRound(B.height * DetectorScaleY)));
		Candidates.push_back(Weak);
	}
	TargetDataArr = applyNMS(Candidates, 0.18f);
	RawCount = TargetDataArr.size();

	if (DetectorScaleX != 1.0 || DetectorScaleY != 1.0)
	{
		for (auto& Target : TargetDataArr)
		{
			Target.BoundingBox.x = cvRound(static_cast<double>(Target.BoundingBox.x) * DetectorScaleX);
			Target.BoundingBox.y = cvRound(static_cast<double>(Target.BoundingBox.y) * DetectorScaleY);
			Target.BoundingBox.width = cvRound(static_cast<double>(Target.BoundingBox.width) * DetectorScaleX);
			Target.BoundingBox.height = cvRound(static_cast<double>(Target.BoundingBox.height) * DetectorScaleY);
			Target.CenterPoint.x = cvRound(static_cast<double>(Target.CenterPoint.x) * DetectorScaleX);
			Target.CenterPoint.y = cvRound(static_cast<double>(Target.CenterPoint.y) * DetectorScaleY);
		}
	}

	// EO retains its coordinate-based overlay suppression. In IR, a visible
	// feature can legitimately stay at one image location; position alone must
	// not delete its track. Thermal cleanup and confirmation reject IR noise.
	const auto Unfiltered = TargetDataArr;
	if (AI_Type != 3U)
		TargetDataArr = TargetLimit != 0U ? filterRepeatedCoordinates(TargetDataArr)
			: filterStationaryTargets(TargetDataArr);
	for (const auto& Detection : Unfiltered)
	{
		bool Kept = false;
		for (const auto& Accepted : TargetDataArr)
			if (Accepted.BoundingBox == Detection.BoundingBox) { Kept = true; break; }
		if (!Kept) Rejected.push_back(Detection);
	}
	SuppressedCount = Rejected.size();

	// Match every image observation before selecting the nearest N outputs.
	// Otherwise a change in ranking incorrectly becomes a detector miss.
	auto& Continuity = BlurState;
	// A blob covering several confirmed predicted centres is ambiguous. Do not
	// give the shared box to one target or invent a new ID for it. Preserve each
	// existing trajectory until separate observations return (within eight misses).
	vector<Rect> MergedRegions;
	vector<struct _AIData_> SeparateDetections;
	for (const auto& Detection : TargetDataArr)
	{
		int Covered = 0;
		double SmallestArea = 1e30;
		for (const auto& Track : Continuity.Tracks)
		{
			if (Track.Hits < 2) continue;
			const Point2f PredictedCentre = Track.Centre + Track.Velocity;
			const Rect& Box = Detection.BoundingBox;
			if (PredictedCentre.x >= Box.x && PredictedCentre.x < Box.x + Box.width &&
				PredictedCentre.y >= Box.y && PredictedCentre.y < Box.y + Box.height)
			{
				++Covered;
				SmallestArea = FindMin(SmallestArea, static_cast<double>(Track.Target.BoundingBox.area()));
			}
		}
		if (Covered >= 2 && Detection.BoundingBox.area() >= 1.5 * SmallestArea)
			MergedRegions.push_back(Detection.BoundingBox);
		else SeparateDetections.push_back(Detection);
	}
	TargetDataArr.swap(SeparateDetections);
	vector<bool> TrackUsed(Continuity.Tracks.size(), false);
	vector<_DoGContinuityTrack_> UpdatedTracks;
	int Matched = 0, Reacquired = 0, Created = 0, Predicted = 0, Expired = 0;
	// Choose the closest observation/track pairs globally. Confidence ordering
	// must not let a nearby sharp distractor steal a blurred target's identity.
	struct Association { double Distance; size_t Detection, Track; };
	vector<Association> Associations;
	for (size_t d = 0; d < TargetDataArr.size(); ++d)
	{
		const auto& Detection = TargetDataArr[d];
		const Point2f Centre = _dogBoxCentre(Detection.BoundingBox);
		for (size_t t = 0; t < Continuity.Tracks.size(); ++t)
		{
			const auto& Previous = Continuity.Tracks[t];
			const Rect& PreviousBox = Previous.Target.BoundingBox;
			const double Distance = norm(Centre - (Previous.Centre + Previous.Velocity));
			const double Gate = FindMax(24.0, 1.5 * FindMax(PreviousBox.width, PreviousBox.height));
			const double SizeRatio = static_cast<double>(Detection.BoundingBox.area()) / FindMax(1, PreviousBox.area());
			// IR thresholding can expose only a small hot core in one frame and
			// a wider footprint in the next. Keep the spatial gate, but allow that
			// size change instead of assigning a fresh, unconfirmed identity.
			const double MinRatio = AI_Type == 3U ? 0.10 : 0.25;
			const double MaxRatio = AI_Type == 3U ? 10.0 : 4.0;
			if (Distance <= Gate && SizeRatio >= MinRatio && SizeRatio <= MaxRatio)
				Associations.push_back({ Distance, d, t });
		}
	}
	std::sort(Associations.begin(), Associations.end(), [](const Association& A, const Association& B)
		{
			if (A.Distance != B.Distance) return A.Distance < B.Distance;
			if (A.Detection != B.Detection) return A.Detection < B.Detection;
			return A.Track < B.Track;
		});
	vector<int> Assignment(TargetDataArr.size(), -1);
	for (const auto& Pair : Associations)
		if (Assignment[Pair.Detection] < 0 && !TrackUsed[Pair.Track])
		{
			Assignment[Pair.Detection] = static_cast<int>(Pair.Track);
			TrackUsed[Pair.Track] = true;
		}
	for (size_t d = 0; d < TargetDataArr.size(); ++d)
	{
		auto& Detection = TargetDataArr[d];
		const Point2f Centre = _dogBoxCentre(Detection.BoundingBox);
		const int BestTrack = Assignment[d];
		_DoGContinuityTrack_ Track;
		if (BestTrack >= 0)
		{
			const auto& Previous = Continuity.Tracks[BestTrack];
			Track = Previous;
			Track.Velocity = 0.60f * Previous.Velocity + 0.40f *
				(Centre - Previous.LastObservedCentre) / static_cast<float>(Previous.MissedFrames + 1);
			Track.Hits++;
			TrackUsed[BestTrack] = true;
			++Matched;
			if (Previous.MissedFrames > 0) ++Reacquired;
		}
		else
		{
			Track.Target.TrackID = Continuity.NextTrackID++;
			if (Continuity.NextTrackID == 0) Continuity.NextTrackID = 1;
			++Created;
		}
		Detection.TrackID = Track.Target.TrackID;
		Track.Target = Detection;
		Track.Merged = false;
		Track.WeakAcquired = std::find(AcquiredBoxes.begin(), AcquiredBoxes.end(), Detection.BoundingBox) != AcquiredBoxes.end();
		Track.BlurRecovered = std::find(RecoveredBoxes.begin(), RecoveredBoxes.end(), Detection.BoundingBox) != RecoveredBoxes.end();
		Track.Centre = Track.LastObservedCentre = Centre;
		Track.MissedFrames = 0;
		UpdatedTracks.push_back(Track);
	}
	size_t ObservedCandidateCount = TargetDataArr.size();
	for (size_t t = 0; t < Continuity.Tracks.size(); ++t)
	{
		if (TrackUsed[t]) continue;
		auto Track = Continuity.Tracks[t];
		bool Suppressed = false;
		for (const auto& RejectedTarget : Rejected)
			if (rectIOU(Track.Target.BoundingBox, RejectedTarget.BoundingBox) > 0.18f ||
				norm(Track.Centre - _dogBoxCentre(RejectedTarget.BoundingBox)) <= 3.0)
			{
				Suppressed = true; break;
			}
		if (Suppressed || Track.Hits < (AI_Type == 3U ? IRConfig.confirmationFrames : 2) || ++Track.MissedFrames > 8)
		{
			++Expired; continue;
		}
		Track.Centre += Track.Velocity; // retain fractional motion between frames
		Track.Merged = false;
		for (const auto& Region : MergedRegions)
			if (Track.Centre.x >= Region.x && Track.Centre.x < Region.x + Region.width &&
				Track.Centre.y >= Region.y && Track.Centre.y < Region.y + Region.height)
			{
				Track.Merged = true; break;
			}
		Rect Box = Track.Target.BoundingBox;
		Box.x = cvRound(Track.Centre.x - Box.width * 0.5f);
		Box.y = cvRound(Track.Centre.y - Box.height * 0.5f);
		Box = _dogClampBox(Box, VideoFrame.size());
		if (Box.empty()) { ++Expired; continue; }
		bool Duplicate = false;
		for (const auto& Detection : TargetDataArr)
		{
			if (AI_Type == 3U)
			{
				bool Confirmed = false;
				for (const auto& Updated : UpdatedTracks)
					if (Updated.Target.TrackID == Detection.TrackID && Updated.Hits >= IRConfig.confirmationFrames)
					{
						Confirmed = true; break;
					}
				if (!Confirmed) continue;
			}
			if (rectIOU(Box, Detection.BoundingBox) > 0.18f) { Duplicate = true; break; }
		}
		if (Duplicate) { ++Expired; continue; }
		Track.Target.BoundingBox = Box;
		Track.Target.CenterPoint = Point(Box.x + Box.width / 2, Box.y + Box.height / 2);
		Track.Target.Confidance *= 0.85f;
		TargetDataArr.push_back(Track.Target);
		UpdatedTracks.push_back(Track);
		++Predicted;
	}
	if (AI_Type == 3U)
	{
		// Confirmation must precede output ranking. A nearer tentative blob
		// must not displace an established observation or its short prediction.
		vector<struct _AIData_> Confirmed;
		size_t ConfirmedObservations = 0;
		for (size_t i = 0; i < TargetDataArr.size(); ++i)
		{
			const auto& detection = TargetDataArr[i];
			for (const auto& track : UpdatedTracks)
				if (track.Target.TrackID == detection.TrackID && track.Hits >= IRConfig.confirmationFrames)
				{
					Confirmed.push_back(detection);
					if (i < ObservedCandidateCount) ++ConfirmedObservations;
					break;
				}
		}
		TargetDataArr.swap(Confirmed);
		ObservedCandidateCount = ConfirmedObservations;
	}
	if (TargetLimit != 0U) selectNearestCentreTargets(VideoFrame.size(), ObservedCandidateCount);
	// Retain a bounded history of tracks without an output slot. Established
	// tracks keep the normal eight-miss window; tentative IR tracks must be
	// observed again immediately and are never exported before confirmation.
	vector<_DoGContinuityTrack_> SelectedTracks, HiddenTracks;
	for (auto Track : UpdatedTracks)
	{
		Track.OutputSelected = false;
		for (const auto& Selected : TargetDataArr)
			if (Track.Target.TrackID == Selected.TrackID) { Track.OutputSelected = true; break; }
		if (Track.OutputSelected) SelectedTracks.push_back(Track);
		else if (AI_Type == 3U || Track.Hits >= 2) HiddenTracks.push_back(Track);
	}
	std::sort(HiddenTracks.begin(), HiddenTracks.end(), [&](const _DoGContinuityTrack_& A, const _DoGContinuityTrack_& B)
		{
			if (AI_Type == 3U)
			{
				const bool AConfirmed = A.Hits >= IRConfig.confirmationFrames;
				const bool BConfirmed = B.Hits >= IRConfig.confirmationFrames;
				if (AConfirmed != BConfirmed) return AConfirmed;
			}
			if (A.MissedFrames != B.MissedFrames) return A.MissedFrames < B.MissedFrames;
			if (A.Target.Confidance != B.Target.Confidance) return A.Target.Confidance > B.Target.Confidance;
			return A.Target.TrackID < B.Target.TrackID;
		});
	// Tentative IR observations need history independently of output slots to
	// reach confirmation. Bound the pool, prioritizing established identities.
	const size_t PoolLimit = TargetLimit == 0U ? 5000U :
		FindMin(5000U, FindMax(AI_Type == 3U ? 64U : 0U, 2U * TargetLimit));
	const size_t HiddenRoom = PoolLimit > SelectedTracks.size() ? PoolLimit - SelectedTracks.size() : 0;
	if (HiddenTracks.size() > HiddenRoom) HiddenTracks.resize(HiddenRoom);
	int ObservedOutput = 0, PredictedOutput = 0, RecoveredOutput = 0, MergedOutput = 0, AcquiredOutput = 0, NewOutput = 0;
	for (const auto& Track : SelectedTracks)
	{
		if (Track.MissedFrames > 0) { ++PredictedOutput; if (Track.Merged) ++MergedOutput; }
		else
		{
			++ObservedOutput;
			if (Track.BlurRecovered) ++RecoveredOutput;
			if (Track.WeakAcquired) ++AcquiredOutput;
			if (Track.Hits == 1) ++NewOutput;
		}
	}
	Continuity.Tracks = std::move(SelectedTracks);
	Continuity.Tracks.insert(Continuity.Tracks.end(), HiddenTracks.begin(), HiddenTracks.end());
	++Continuity.FrameNumber;

	drawBoxes(VideoFrame);

	return;
}
