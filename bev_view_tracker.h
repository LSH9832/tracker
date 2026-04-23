#ifndef LIDAR_BEV_VIEW_TRACKER_H
#define LIDAR_BEV_VIEW_TRACKER_H

#include "ucmc_track/tracker.hpp"
#include "image_utils/detect_process.h"

#include "pylike/logger.h"

#include <sensor/ClusterInfos.h>


namespace UCMCTrack {

    class BEVViewTracker {
    public:
        BEVViewTracker(
            int xrange=200, 
            int yrange=200, 
            float xmin=5.0,
            float ymin=-25.0,
            float grid_size=0.3,
            int num_threshold=50
        ): xrange_(xrange),
           yrange_(yrange),
           xmin_(xmin),
           ymin_(ymin),
           grid_size_(grid_size),
           num_threshold_(num_threshold)
        {
            init_track_params();
        }


        // template <class ClusterInfos>
        // void track(ClusterInfos& infos) {

        void track(sensor::ClusterInfos& infos) {

            // TODO 只将点数量大于阈值的目标进行跟踪
            std::vector<int> less, more;   // 点数少的和点数多（以阈值为分界线）的下角标
            std::vector<detect::Object> less_objs, more_objs;  // 分别进行判定

            // 将infos中的目标信息转为BEV视角下的目标信息
            // std::vector<detect::Object> objs;

            int idx=0;
            for(auto& info: infos.infos)
            {
                detect::Object obj;
                obj.label = info.label;
                obj.prob = MAX(1.0, info.point_count / 50);
                obj.rect.y = (info.xmin - xmin_) / grid_size_;
                obj.rect.x = (info.ymin - ymin_) / grid_size_;
                obj.rect.height = (info.xmax - info.xmin) / grid_size_;
                obj.rect.width = (info.ymax - info.ymin) / grid_size_;
                // objs.push_back(obj);
                if (info.point_count < num_threshold_)
                {
                    less.push_back(idx++);
                    less_objs.push_back(obj);
                }
                else
                {
                    more.push_back(idx++);
                    more_objs.push_back(obj);
                }
            }
            // 进行跟踪
            std::vector<UCMC::Obj> less_track_result = less_tracker_.update(less_objs);
            std::vector<UCMC::Obj> more_track_result = more_tracker_.update(more_objs);

            // std::vector<UCMC::Obj> track_result = tracker_.update(objs);

            // 将id信息赋值回去
            int success_track_count = 0;
            // for(int i=0;i<track_result.size();i++)
            // {
            //     infos.infos[i].id = track_result[i].track_idx;
            //     if(track_result[i].track_idx) success_track_count++;
            // }

            for(int i=0;i<less_track_result.size();i++)
            {
                infos.infos[less[i]].id = -2 - less_track_result[i].track_idx;
            }

            for(int i=0;i<more_track_result.size();i++)
            {
                infos.infos[more[i]].id = more_track_result[i].track_idx;
                if (more_track_result[i].track_idx) success_track_count++;
            }

            // 与之前正在被跟踪的对象进行匹配，移除超过max_age帧无结果的，并添加新增的
            std::vector<int> idx2remove;
            std::vector<int> idx_added_less = {0}, idx_added_more = {0};
            idx_added_less.resize(less_track_result.size());
            idx_added_more.resize(more_track_result.size());

            float smooth=0.7;  // 速度平滑系数

            for(int i=0;i<tracks_.size();i++) 
            {
                tracks_[i].age++;
                if (tracks_[i].id > 0) {
                    for(int j=0;j<more_track_result.size();j++) 
                    {
                        // 如果id匹配，则更新信息
                        if (tracks_[i].id == more_track_result[j].track_idx)
                        {
                            
                            float cx = (infos.infos[more[j]].xmax + infos.infos[more[j]].xmin) / 2;
                            float cy = (infos.infos[more[j]].ymax + infos.infos[more[j]].ymin) / 2;
                            float dx = cx - tracks_[i].cx;
                            float dy = cy - tracks_[i].cy;
                            double dt = infos.time - tracks_[i].time;
                            tracks_[i].cx = cx;
                            tracks_[i].cy = cy;

                            if (tracks_[i].exist_times > 1)
                            {
                                tracks_[i].vx *= smooth;
                                tracks_[i].vx += (1.0 - smooth) * (dx / dt);
                                tracks_[i].vy *= smooth;
                                tracks_[i].vy += (1.0 - smooth) * (dy / dt);
                            }
                            else 
                            {
                                tracks_[i].vx = dx / dt;
                                tracks_[i].vy = dy / dt;
                            }

                            if (more_track_result[j].obj.label>0) {
                                DEBUG << more_track_result[j].track_idx << ", vx:"
                                    << tracks_[i].vx << "m/s, vy:"
                                    << tracks_[i].vy << "m/s, num points: "
                                    << infos.infos[more[j]].point_count << ENDL;
                            }


                            tracks_[i].exist_times++;
                            tracks_[i].age=0;
                            tracks_[i].time = infos.time;

                            infos.infos[more[j]].vx = tracks_[i].vx;
                            infos.infos[more[j]].vy = tracks_[i].vy;
                            
                            idx_added_more[j] = 1;
                            
                            break;
                        }
                    }
                }
                else {
                    for(int j=0;j<less_track_result.size();j++) 
                    {
                        // 如果id匹配，则更新信息
                        if (tracks_[i].id == less_track_result[j].track_idx)
                        {
                            
                            float cx = (infos.infos[less[j]].xmax + infos.infos[less[j]].xmin) / 2;
                            float cy = (infos.infos[less[j]].ymax + infos.infos[less[j]].ymin) / 2;
                            float dx = cx - tracks_[i].cx;
                            float dy = cy - tracks_[i].cy;
                            double dt = infos.time - tracks_[i].time;
                            tracks_[i].cx = cx;
                            tracks_[i].cy = cy;

                            if (tracks_[i].exist_times > 1)
                            {
                                tracks_[i].vx *= smooth;
                                tracks_[i].vx += (1.0 - smooth) * (dx / dt);
                                tracks_[i].vy *= smooth;
                                tracks_[i].vy += (1.0 - smooth) * (dy / dt);
                            }
                            else 
                            {
                                tracks_[i].vx = dx / dt;
                                tracks_[i].vy = dy / dt;
                            }

                            if (less_track_result[j].obj.label>0) {
                                DEBUG << less_track_result[j].track_idx << ", vx:"
                                    << tracks_[i].vx << "m/s, vy:"
                                    << tracks_[i].vy << "m/s, num points: "
                                    << infos.infos[less[j]].point_count << ENDL;
                            }


                            tracks_[i].exist_times++;
                            tracks_[i].age=0;
                            tracks_[i].time = infos.time;

                            infos.infos[less[j]].vx = tracks_[i].vx;
                            infos.infos[less[j]].vy = tracks_[i].vy;
                            
                            idx_added_less[j] = 1;
                            
                            break;
                        }
                    }
                }

                if (tracks_[i].age > track_params_.max_age / 2) 
                {
                    idx2remove.push_back(i);
                }
            }

            // 移除多帧无结果的目标
            int erase_count=0;
            for(int& idx: idx2remove) 
            {
                tracks_.erase(tracks_.begin()+idx-erase_count);
                erase_count++;
            }

            // 添加新目标
            for(int i=0;i<idx_added_more.size();i++)
            {
                if (!idx_added_more[i])
                {
                    if (more_track_result[i].track_idx) 
                    {
                        TrackInfo new_info;
                        new_info.id = more_track_result[i].track_idx;
                        new_info.cx = (infos.infos[more[i]].xmax + infos.infos[more[i]].xmin) / 2;
                        new_info.cy = (infos.infos[more[i]].ymax + infos.infos[more[i]].ymin) / 2;
                        new_info.time = infos.time;
                        new_info.exist_times = 1;
                        tracks_.push_back(new_info);
                    }
                }
            }

            for(int i=0;i<idx_added_less.size();i++)
            {
                if (!idx_added_less[i])
                {
                    if (-less_track_result[i].track_idx) 
                    {
                        TrackInfo new_info;
                        new_info.id = -less_track_result[i].track_idx;
                        new_info.cx = (infos.infos[less[i]].xmax + infos.infos[less[i]].xmin) / 2;
                        new_info.cy = (infos.infos[less[i]].ymax + infos.infos[less[i]].ymin) / 2;
                        new_info.time = infos.time;
                        new_info.exist_times = 1;
                        tracks_.push_back(new_info);
                    }
                }
            }

            DEBUG << "num tracks:" << tracks_.size() << ", success track object num: " << success_track_count << ENDL;
            

        }

    private:
        struct TrackInfo
        {
            int id=0;
            float cx=0.;
            float cy=0.;
            float vx=0.;
            float vy=0.;
            int age=0;
            double time=0.0;
            int exist_times=0;
        };

        int xrange_=0;
        int yrange_=0;
        float xmin_=0.0, ymin_=0.0;
        float grid_size_=0.3;
        int num_threshold_=50;
        UCMC::Params track_params_;
        // UCMC::Tracker tracker_;
        UCMC::Tracker less_tracker_, more_tracker_;
        std::vector<TrackInfo> tracks_;

        void init_track_params() {
            track_params_.a1 = 100;
            track_params_.a2 = 100;
            track_params_.wx = 5;
            track_params_.wy = 5;
            track_params_.vmax = 10;
            track_params_.max_age = 10;
            track_params_.high_score = 0.5;
            track_params_.conf_threshold = 0.01;
            track_params_.dt = 0.1;
            double f = 60.0 / grid_size_;
            track_params_.Ki = {f, 0.0, (double)yrange_/2, 0.0,
                                0.0, f, (double)xrange_/2, 0.0,
                                0.0, 0.0, 1.0, 0.0};
            track_params_.Ko = {0.0, 1.0, 0.0, 0.0,
                                -1.0, 0.0, 0.0, 1.0,
                                0.0, 0.0, 1.0, 100.0};

            // tracker_.setParams(track_params_);
            less_tracker_.setParams(track_params_);
            more_tracker_.setParams(track_params_);
        }
    };


}





#endif
