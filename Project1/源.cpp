#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <queue>
#include <iomanip>

using namespace std;
using namespace cv;

#define ERROR -1
#define DONE 0

// 总开关
// #define DEBUG_ALL

#ifdef DEBUG_ALL
#define DEBUG_THRESHOLD
#define DEBUG_RES
#define DEBUG_BLUR
#define DEBUG_ER_DE
#define DEBUG_FOOLD
#define DEBUG_ROI
#define DEBUG_ITEM
#define DEBUG_LINES
#endif

typedef pair<int, pair<int, int>> PIII;
typedef pair<int, int> PII;

// detectSolution 类的定义
class detectSolution {
private:
    string sampleImgPath;
    Mat src_image, src_copy_image, gray_image, threshold_image, rotated_image, res_image, ROI_image;
    vector<int> rows_element;
    vector<Point> points;
    vector<PIII> ans;
    vector<int> num_area;
    vector<PII> num_position;
    vector<Mat> num_ROI_rect;
    string res_str;
    double ChNum, StrNum, average;
    Range ROI_range, ROI_range_x;

private:
    void ImgRectify(Mat& pic, Mat& BinaryFlat);
    void get_average_light(Mat _src);
    double CalcImg(Mat inputImg);
    char CheckImg(Mat inputImg, int idx);
    void FloodFill(Mat& pic);
    Mat get_res_image(Mat& src_image, int type);
    Mat get_res_image2(Mat& src_image, int type);
    Mat get_res_image3(Mat& src_image, int type);
    void resize_stand();
    void find_ROI();

public:
    detectSolution(string sample_path) : sampleImgPath(sample_path) { ROI_range.end = 0; ROI_range.start = 0; }
    string get_res();
    double getChNum();
    double getStrNum();
    int fit(string src_path, int model);
};

// detectSolution 类的实现
double detectSolution::CalcImg(Mat inputImg) {
    double nums = 0;
    int temp = 0;
    for (int i = 0; i < inputImg.rows; i++) {
        for (int j = 0; j < inputImg.cols; j++) {
            if (inputImg.ptr(i)[j] != 0) {
                nums += inputImg.ptr(i)[j];
                temp++;
            }
        }
    }
    return nums / (inputImg.rows * inputImg.cols);
}

int SortMid(int val[]) {
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 8 - i; j++)
            if (val[j] > val[j + 1]) {
                int tmp = val[j];
                val[j] = val[j + 1];
                val[j + 1] = tmp;
            }
    return val[4];
}

void ImgDenoise(Mat& pic, Mat& ImgClear) {
    int dx[] = { 0,-1,0,1,-1,1,-1,0,1 };
    int dy[] = { 0,1,1,1,0,0,-1,-1,-1 };
    ImgClear = Mat(pic.rows, pic.cols, CV_8UC1);
    int val[10], mid;
    for (int i = 0; i < pic.rows; i++) {
        for (int j = 0; j < pic.cols; j++) {
            if (i == 0 || j == 0 || i == pic.rows - 1 || j == pic.cols - 1) {
                ImgClear.at<uchar>(i, j) = pic.at<uchar>(i, j);
                continue;
            }
            for (int k = 0; k < 9; k++)
                val[k] = pic.at<uchar>(i + dx[k], j + dy[k]);
            mid = SortMid(val);
            ImgClear.at<uchar>(i, j) = mid;
        }
    }
}

void detectSolution::get_average_light(Mat _src) {
    double sum = 0;
    for (int i = 0; i < _src.rows; i++) {
        for (int j = 0; j < _src.cols; j++) {
            sum += _src.ptr(i)[j];
        }
    }
    this->average = sum / (_src.rows * _src.cols);
}

bool MCompare(pair<int, double> a, pair<int, double> b) {
    return a.second < b.second;
}

char detectSolution::CheckImg(Mat inputImg, int idx) {
    int S = inputImg.rows * inputImg.cols;
    if (S <= 630 && (double)inputImg.rows / inputImg.cols < 1) return ' ';
    vector<String> sampleImgFN;
    glob(sampleImgPath, sampleImgFN, false);
    int sampleImgNums = sampleImgFN.size();
    pair<int, double>* nums = new pair<int, double>[sampleImgNums];
    for (int i = 0; i < sampleImgNums; i++) {
        Mat numImg = imread(sampleImgFN[i], 0);
        Mat delImg, demo_del_image;
        resize(inputImg, inputImg, Size(numImg.cols, numImg.rows));
        absdiff(numImg, inputImg, delImg);
        matchTemplate(inputImg, numImg, demo_del_image, TM_SQDIFF_NORMED);
        nums[i].first = i;
        nums[i].second = CalcImg(delImg);
    }
    sort(nums, nums + sampleImgNums, MCompare);
    int ans_idx = 0;
    for (int i = 0; i < sampleImgNums; ++i) {
        if (idx > 5) {
            while (nums[ans_idx].first / 3 >= 10 || nums[ans_idx].first == 14) ans_idx++;
        }
        else if (idx < 2) {
            while (nums[ans_idx].first / 3 <= 9 && nums[ans_idx].first != 14) ans_idx++;
        }
    }
    int index = nums[ans_idx].first / 3;
    switch (index) {
    case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8: case 9:
        return index + '0';
    case 10: return 'B';
    case 11: return 'I';
    case 12: return 'N';
    case 13: return 'S';
    case 14: return 'X';
    default: return ' ';
    }
}

void detectSolution::FloodFill(Mat& pic) {
    int dx[] = { -1,0,1,-1,1,-1,0,1 };
    int dy[] = { 1,1,1,0,0,-1,-1,-1 };
    queue<PII> q;
    for (int i = 0; i < pic.cols; i++) {
        for (int j = 0; j < 1 || (ROI_range.start < ROI_range.end && j < ROI_range.start); j++)
            if (pic.at<uchar>(j, i) != 0) q.push({ j,i });
    }
    for (int i = 0; i < pic.cols; i++) {
        for (int j = pic.rows - 1; j >= pic.rows - 1; j--)
            if (pic.at<uchar>(j, i) != 0) q.push({ j,i });
    }
    for (int i = 0; i < pic.rows; i++) {
        for (int j = 0; j < 1 || (ROI_range_x.start < ROI_range_x.end && j < ROI_range_x.start); j++)
            if (pic.at<uchar>(i, j) != 0) q.push({ i,j });
    }
    for (int i = 0; i < pic.rows; i++) {
        for (int j = pic.cols - 1; j >= pic.cols - 1; j--)
            if (pic.at<uchar>(i, j) != 0) q.push({ i,j });
    }
    while (!q.empty()) {
        PII t = q.front(); q.pop();
        int x = t.first, y = t.second;
        for (int i = 0; i < 8; i++) {
            int nx = x + dx[i], ny = y + dy[i];
            if (ROI_range.start < ROI_range.end && (nx >= ROI_range.start && nx <= ROI_range.end) &&
                ROI_range_x.start < ROI_range_x.end && (ny >= ROI_range_x.start && ny <= ROI_range_x.end)) continue;
            if (nx < 0 || ny < 0 || nx >= pic.rows || ny >= pic.cols) continue;
            if (pic.at<uchar>(nx, ny) != 0) {
                pic.at<uchar>(nx, ny) = 0;
                q.push({ nx,ny });
            }
        }
    }
}

void detectSolution::ImgRectify(Mat& pic, Mat& BinaryFlat) {
    Mat pic_edge;
    Sobel(pic, pic_edge, -1, 0, 1, 5);
    vector<Vec2f> Line;
    HoughLines(pic_edge, Line, 1, CV_PI / 180, 180, 0, 0);
#ifdef DEBUG_LINES
    for (size_t i = 0; i < Line.size(); i++) {
        float rho = Line[i][0];
        float theta = Line[i][1];
        Point pt1, pt2;
        double a = cos(theta), b = sin(theta);
        double x0 = a * rho, y0 = b * rho;
        pt1.x = cvRound(x0 + 1000 * (-b));
        pt1.y = cvRound(y0 + 1000 * (a));
        pt2.x = cvRound(x0 - 1000 * (-b));
        pt2.y = cvRound(y0 - 1000 * (a));
        if ((pt1.y >= this->res_image.rows * 0.50 && pt2.y >= this->res_image.rows * 0.50)) continue;
        line(src_copy_image, pt1, pt2, Scalar(0, 255, 0), 1, LINE_AA);
    }
#endif
    double Angle = 0;
    int LineCnt = 0;
    for (int i = 0; i < Line.size(); i++) {
        float rho = Line[i][0];
        float theta = Line[i][1];
        if (Line[i][1] < 1.2 || Line[i][1] > 1.8) continue;
        Angle += Line[i][1];
        LineCnt++;
    }
    if (LineCnt == 0) Angle = CV_PI / 2;
    else Angle /= LineCnt;
    Angle = 180 * Angle / CV_PI - 90;
    Mat pic_tmp = getRotationMatrix2D(Point(pic.cols / 2, pic.rows / 2), Angle, 1);
    Size src_size = Size(pic.cols * 1.42, pic.rows);
    warpAffine(pic, BinaryFlat, pic_tmp, src_size);
    warpAffine(this->src_copy_image, this->src_copy_image, pic_tmp, src_size);
    FloodFill(BinaryFlat);
}

Mat detectSolution::get_res_image(Mat& src_image, int type) {
    cv::copyMakeBorder(src_image, src_image, 15, 5, 5, 0, BORDER_CONSTANT, Scalar(179, 164, 161));
    this->src_image.copyTo(src_copy_image);
    cvtColor(src_image, gray_image, COLOR_RGB2GRAY);
    Mat dilate_image, erode_image;
    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    dilate(gray_image, erode_image, element);
    erode(erode_image, erode_image, element);
    Mat gaussian_image, bilateral_image;
    ImgDenoise(erode_image, gaussian_image);
#ifdef DEBUG_BLUR
    imshow("gaussian_image", gaussian_image);
    waitKey(0);
#endif
    this->get_average_light(gaussian_image);
    threshold(gaussian_image, threshold_image, 0, 255, type | THRESH_OTSU);
#ifdef DEBUG_THRESHOLD
    imshow("threshold_image", threshold_image);
    waitKey(0);
#endif
    Mat res_image;
    ImgRectify(threshold_image, res_image);
    return res_image;
}

Mat detectSolution::get_res_image2(Mat& src_image, int type) {
    this->src_image.copyTo(src_copy_image);
    cvtColor(src_image, gray_image, COLOR_RGB2GRAY);
    Mat dilate_image, erode_image;
    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    dilate(gray_image, erode_image, element);
    erode(erode_image, erode_image, element);
    Mat gaussian_image, bilateral_image;
    ImgDenoise(erode_image, gaussian_image);
#ifdef DEBUG_BLUR
    imshow("gaussian_image", gaussian_image);
    waitKey(0);
#endif
    this->get_average_light(gaussian_image);
    threshold(gaussian_image, threshold_image, 0, 255, type | THRESH_OTSU);
#ifdef DEBUG_THRESHOLD
    imshow("threshold_image", threshold_image);
    waitKey(0);
#endif
    Mat res_image;
    ImgRectify(threshold_image, res_image);
    return res_image;
}

Mat detectSolution::get_res_image3(Mat& src_image, int type) {
    cv::copyMakeBorder(src_image, src_image, 15, 5, 5, 0, BORDER_CONSTANT, Scalar(179, 164, 161));
    this->src_image.copyTo(src_copy_image);
    cvtColor(src_image, gray_image, COLOR_RGB2GRAY);
    Mat dilate_image, erode_image;
    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    dilate(gray_image, erode_image, element);
    erode(erode_image, erode_image, element);
    Mat gaussian_image, bilateral_image;
    ImgDenoise(erode_image, gaussian_image);
#ifdef DEBUG_BLUR
    imshow("gaussian_image", gaussian_image);
    waitKey(0);
#endif
    this->get_average_light(gaussian_image);
    adaptiveThreshold(gaussian_image, threshold_image, 255, ADAPTIVE_THRESH_MEAN_C, type, 159, 18);
#ifdef DEBUG_THRESHOLD
    imshow("threshold_image", threshold_image);
    waitKey(0);
#endif
    Mat res_image;
    ImgRectify(threshold_image, res_image);
    return res_image;
}

void detectSolution::resize_stand() {
    double width = 1200;
    double height = width * (double)src_image.rows / src_image.cols;
    resize(src_image, src_image, cv::Size(width, height));
}

void detectSolution::find_ROI() {
    ans.clear();
    points.clear();
    rows_element.clear();
    for (int i = 0; i < res_image.rows; i++) {
        int sum = 0;
        uchar* ff = res_image.ptr(i);
        for (int j = 0; j < res_image.cols; j++) {
            if (*(ff + j) >= 100) sum++;
        }
        rows_element.push_back(sum);
        points.push_back(Point(sum / 2, i));
        if (i) line(src_copy_image, points[max(0, i - 1)], points[i], Scalar(255, 0, 0), 2);
    }

    int idx = -1;
    for (int i = 0; i < rows_element.size() / 2; i++) {
        if (rows_element[i] >= 35) {
            PIII item = { ++idx, {i, 0} };
            ans.push_back(item);
            int idx = i;
            while (rows_element[idx] >= 35) {
                idx++;
            }
            ans[item.first].second.second = idx;
            i = ++idx;
        }
    }
    int _begin = ans[max(0, (int)ans.size() - 2)].second.first, _end = ans[max(0, (int)ans.size() - 2)].second.second;
    priority_queue<double> heap;
    if (_end - _begin >= 400 || _end - _begin <= 40) {
        ans.clear();
        idx = -1;
        for (int i = 0; i < rows_element.size() / 2; i++) {
            if (rows_element[i] >= 35 && (!heap.size() || heap.top() - rows_element[i] <= 300)) {
                heap.push(rows_element[i]);
                PIII item = { ++idx, {i, 0} };
                ans.push_back(item);
                int idx = i;
                while (rows_element[idx] >= 35 && heap.top() - rows_element[idx] <= 300) {
                    heap.push(rows_element[idx++]);
                }
                ans[item.first].second.second = idx;
                i = ++idx;
            }
            else {
                while (heap.size()) heap.pop();
            }
        }
        _begin = ans[max(0, (int)ans.size() - 2)].second.first, _end = ans[max(0, (int)ans.size() - 2)].second.second;
    }

    if (_begin >= _end || _begin > 114514) return;

    this->ROI_range = Range(_begin, _end);
    this->ROI_image = res_image(Range(_begin, _end), Range::all());
    num_area.clear();
    num_position.clear();
    for (int i = 0; i < ROI_image.cols; i++) {
        int num = 0;
        for (int j = 0; j < ROI_image.rows; j++) {
            uchar* ch = ROI_image.ptr(j);
            if (*(ch + i) >= 103) num++;
        }
        num_area.push_back(num);
    }

    for (int i = 0; i < num_area.size(); i++) {
        if (num_area[i] >= 2) {
            PII item = { max(i - 1, 0), 0 };
            int idx = i;
            while (num_area[idx]) idx++;
            item.second = idx;
            i = idx;
            num_position.push_back(item);
        }
    }
    this->ROI_range_x.start = num_position[0].first;
    this->ROI_range_x.end = num_position[num_position.size() - 1].second;
}

string detectSolution::get_res() {
    return this->res_str;
}

double detectSolution::getChNum() {
    return this->ChNum;
}

double detectSolution::getStrNum() {
    return this->StrNum;
}

int detectSolution::fit(string src_path, int model) {
    this->src_image = imread(src_path);
    if (!this->src_image.data) {
        cout << "src_image_empty!" << endl;
        return ERROR;
    }
    this->resize_stand();
    if (model == 0) {
        this->res_image = this->get_res_image(this->src_image, THRESH_BINARY_INV);
        double _sum = CalcImg(this->res_image);
        if (_sum <= 14) this->res_image = get_res_image(this->src_image, THRESH_BINARY);
    }
    else if (model == 1) {
        this->res_image = this->get_res_image2(this->src_image, THRESH_BINARY_INV);
        double _sum = CalcImg(this->res_image);
        if (_sum <= 14) this->res_image = get_res_image2(this->src_image, THRESH_BINARY);
    }
    else {
        this->res_image = this->get_res_image3(this->src_image, THRESH_BINARY_INV);
        double _sum = CalcImg(this->res_image);
        if (_sum <= 14) this->res_image = get_res_image3(this->src_image, THRESH_BINARY);
    }
    this->find_ROI();
    ImgRectify(threshold_image, res_image);
    this->find_ROI();
#ifdef DEBUG_ROI
    imshow("ROI_image", ROI_image);
    waitKey(0);
#endif
#ifdef DEBUG_LINES
    imshow("lines_image", this->src_copy_image);
    waitKey(0);
#endif
#ifdef DEBUG_RES
    imshow("res", this->res_image);
    waitKey(0);
#endif
    vector<char> ans_;
    this->res_str = "";
    int idx_image = 0;
    for (int i = 0; i < num_position.size(); i++) {
        Mat item_image = ROI_image(Range::all(), Range(num_position[i].first, num_position[i].second));
        int head = 0;
        for (int j = 0; j < item_image.rows; j++) {
            auto ff = item_image.ptr(j);
            int num = 0;
            for (int k = 0; k < item_image.cols; k++) {
                num += ff[k];
            }
            if (num) {
                head = j;
                break;
            }
        }
        int end = 0;
        for (int j = item_image.rows - 1; j >= 0; j--) {
            auto ff = item_image.ptr(j);
            int num = 0;
            for (int k = 0; k < item_image.cols; k++) {
                num += ff[k];
            }
            if (num) {
                end = j;
                break;
            }
        }
        item_image = item_image(Range(head, end), Range::all());
#ifdef DEBUG_ITEM
        imwrite("demo_wobuhaoshuo/" + to_string(i) + ".jpg", item_image);
        imshow("item_image", item_image);
        waitKey(0);
#endif
        num_ROI_rect.push_back(item_image);
        char ch = CheckImg(item_image, i + 1);
        ans_.push_back(ch);
    }
    bool flag = false;
    for (int i = 0; i < ans_.size() && res_str.length() < 17; i++) {
        if (flag) {
            res_str += ans_[i];
        }
        else if ((ans_[i] == 'N' || ans_[i + 1] == '9') && i >= 2) {
            flag = true;
        }
        else if ((ans_[i - 1] == 'N' && ans_[i] == '9') && i < 2) {
            res_str += ans_[i];
            flag = true;
        }
    }
    return DONE;
}

void preprocessImage(Mat& inputImage) {
    // 图像灰度化处理
    Mat grayImage;
    cvtColor(inputImage, grayImage, COLOR_BGR2GRAY);

    // 中值滤波
    Mat medianImage;
    medianBlur(grayImage, medianImage, 5);

    // 图像二值化
    Mat binaryImage;
    threshold(medianImage, binaryImage, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // 边界填充
    Mat paddedImage;
    copyMakeBorder(binaryImage, paddedImage, 10, 10, 10, 10, BORDER_CONSTANT, Scalar(0));

    // Sobel边缘检测
    Mat sobelImage;
    Sobel(paddedImage, sobelImage, CV_8U, 1, 0, 3);

    // Hough直线检测
    Mat linesImage;
    vector<Vec2f> lines;
    HoughLines(sobelImage, lines, 1, CV_PI / 180, 100);

    // 倾斜修正
    Mat correctedImage;
    if (!lines.empty()) {
        float angle = lines[0][1];
        Mat rotationMatrix = getRotationMatrix2D(Point(inputImage.cols / 2, inputImage.rows / 2), angle * 180 / CV_PI - 90, 1.0);
        warpAffine(inputImage, correctedImage, rotationMatrix, inputImage.size());
    }
    else {
        correctedImage = inputImage;
    }

    // 字符框的截取与字符分割
    Mat morphImage;
    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(correctedImage, morphImage, MORPH_CLOSE, element);

    // 模板匹配
    // 这里可以根据需要实现模板匹配逻辑

    // 更新输入图像为处理后的图像
    inputImage = correctedImage;
}

int main() {
    // 初始化摄像头
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "无法打开摄像头" << endl;
        return -1;
    }

    Mat frame;
    bool captureFlag = false;
    string capturedImagePath = "captured_image.jpg";

    cout << "按 's' 键截取屏幕，按 'q' 键退出" << endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            break;
        }

        // 显示视频流
        imshow("ISBN识别系统", frame);

        char key = waitKey(10);
        if (key == 'q' || key == 'Q') {
            break;
        }
        else if (key == 's' || key == 'S') {
            // 截取屏幕
            imwrite(capturedImagePath, frame);
            cout << "已截取图像: " << capturedImagePath << endl;
            captureFlag = true;
        }

        // 如果已截取图像，则进行图像处理和ISBN识别
        if (captureFlag) {
            Mat processedImage = imread(capturedImagePath);
            preprocessImage(processedImage);
            imwrite("processed_image.jpg", processedImage);

            // 调用ISBN识别函数
            detectSolution detector("path_to_sample_images");
            detector.fit("processed_image.jpg", 0);
            string isbn = detector.get_res();

            if (!isbn.empty()) {
                cout << "识别到的ISBN码: " << isbn << endl;
            }
            else {
                cout << "未识别到ISBN码" << endl;
            }

            captureFlag = false;
        }
    }

    // 释放资源
    cap.release();
    destroyAllWindows();
    return 0;
}