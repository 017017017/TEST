/**
* This file is part of ORB-SLAM2.
*
* Copyright (C) 2014-2016 Raúl Mur-Artal <raulmur at unizar dot es> (University of Zaragoza)
* For more information see <https://github.com/raulmur/ORB_SLAM2>
*
* ORB-SLAM2 is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM2 is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with ORB-SLAM2. If not, see <http://www.gnu.org/licenses/>.
*/


#include<iostream>
#include<algorithm>
#include<fstream>
#include<chrono>
#include<unistd.h>  
#include<opencv2/core/core.hpp>
#include<opencv2/highgui/highgui.hpp>

#include<System.h>

using namespace std;

int main(int argc, char **argv)
{
    if(argc != 4)
    {
        cerr << endl << "Usage: ./mono_video path_to_vocabulary path_to_settings path_to_video" << endl;
        cerr << endl << "Example: ./mono_video Vocabulary/ORBvoc.txt Examples/Monocular/TUM1.yaml /home/user/video.mp4" << endl;
        return 1;
    }

    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    ORB_SLAM2::System SLAM(argv[1],argv[2],ORB_SLAM2::System::MONOCULAR,true);

    cout << endl << "-------" << endl;
    cout << "Opening video file: " << argv[3] << endl;

    // Open the video file
    cv::VideoCapture cap(argv[3]);
    if(!cap.isOpened())
    {
        cerr << endl << "Failed to open video file: " << argv[3] << endl;
        return 1;
    }

    // Get video properties
    int nFrames = (int)cap.get(CV_CAP_PROP_FRAME_COUNT);
    double fps = cap.get(CV_CAP_PROP_FPS);
    int width = (int)cap.get(CV_CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(CV_CAP_PROP_FRAME_HEIGHT);

    cout << "Video properties:" << endl;
    cout << "  - Resolution: " << width << "x" << height << endl;
    cout << "  - FPS: " << fps << endl;
    cout << "  - Total frames: " << nFrames << endl;
    cout << "-------" << endl << endl;

    // Vector for tracking time statistics
    vector<float> vTimesTrack;

    // Main loop
    cv::Mat frame;
    int ni = 0;
    double tframe = 0;

    cout << "Start processing video ..." << endl;

    while(true)
    {
        // Read a new frame from video
        cap >> frame;
        if(frame.empty())
        {
            cout << endl << "End of video file reached." << endl;
            break;
        }

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t1 = std::chrono::monotonic_clock::now();
#endif

        // Pass the image to the SLAM system
        SLAM.TrackMonocular(frame,tframe);

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t2 = std::chrono::monotonic_clock::now();
#endif

        double ttrack= std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        vTimesTrack.push_back(ttrack);

        // Wait to load the next frame
        double T = (fps > 0) ? (1.0/fps) : 0.033;
        if(ttrack < T)
            usleep((T-ttrack)*1e6);

        tframe += T;
        ni++;

        // Print progress every 30 frames
        if(ni % 30 == 0)
        {
            cout << "Processed frame " << ni;
            if(nFrames > 0)
                cout << " / " << nFrames << " (" << (int)(ni*100/nFrames) << "%)";
            cout << endl;
        }
    }

    // Stop all threads
    SLAM.Shutdown();

    // Tracking time statistics
    if(!vTimesTrack.empty())
    {
        sort(vTimesTrack.begin(),vTimesTrack.end());
        float totaltime = 0;
        for(unsigned int i=0; i<vTimesTrack.size(); i++)
        {
            totaltime+=vTimesTrack[i];
        }
        cout << "-------" << endl << endl;
        cout << "Total frames processed: " << vTimesTrack.size() << endl;
        cout << "median tracking time: " << vTimesTrack[vTimesTrack.size()/2] << endl;
        cout << "mean tracking time: " << totaltime/vTimesTrack.size() << endl;
    }

    // Save camera trajectory
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");

    cap.release();

    return 0;
}
