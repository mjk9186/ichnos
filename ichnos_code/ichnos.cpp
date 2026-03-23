// ichnos.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
#define _CRT_SECURE_NO_WARNINGS

// const int dbg_rank = 12;

#include <boost/mpi.hpp>

#include <iostream>
#include <ctime>

#include "ichnos_options.h"
#include "ichnos_structures.h"
#include "velocity_base.h"
#include "ichnos_XYZ_base.h"
#include "trace.h"
#include "stochasticVelocity.h"
#include "TransientVelocity.h"
#include "velocity_mesh2D.h"
#include "XYZ_mesh2D.h"
#include "ichnos_rwpt.h"

ICHNOS::SingletonGenerator *ICHNOS::SingletonGenerator::_instance = nullptr;

// 粒子结构体（基于 Ichnos 的 Streamline）
struct Particle
{
    int eid;        // 实体 ID
    int sid;        // 流线 ID
    double x, y, z; // 位置
    double rt;      // 时间（可选）
};

// 生成入口边界上的粒子
std::vector<Particle> generateParticlesAtInlet(const std::vector<ICHNOS::vec3> &inletBoundary,
                                               int numParticles,
                                               double zMin, double zMax)
{
    std::vector<Particle> particles;

    // 计算边界总长度
    double totalLength = 0.0;
    for (size_t i = 0; i < inletBoundary.size() - 1; ++i)
    {
        double dx = inletBoundary[i + 1].x - inletBoundary[i].x;
        double dy = inletBoundary[i + 1].y - inletBoundary[i].y;
        totalLength += std::sqrt(dx * dx + dy * dy);
    }

    // 在边界上均匀分布粒子
    double spacing = totalLength / numParticles;
    int particleId = 0;
    double currentLength = 0.0;

    for (size_t i = 0; i < inletBoundary.size() - 1; ++i)
    {
        double segmentLength = std::sqrt(
            std::pow(inletBoundary[i + 1].x - inletBoundary[i].x, 2) +
            std::pow(inletBoundary[i + 1].y - inletBoundary[i].y, 2));

        while (currentLength < (i + 1) * segmentLength && particleId < numParticles)
        {
            double t = currentLength / segmentLength;
            Particle p;
            p.eid = 0;          // 实体 ID
            p.sid = particleId; // 流线 ID
            p.x = inletBoundary[i].x + t * (inletBoundary[i + 1].x - inletBoundary[i].x);
            p.y = inletBoundary[i].y + t * (inletBoundary[i + 1].y - inletBoundary[i].y);
            p.z = zMin + (zMax - zMin) * (static_cast<double>(rand()) / RAND_MAX); // 随机 z
            p.rt = 0.0;                                                            // 初始时间

            particles.push_back(p);
            particleId++;
            currentLength += spacing;
        }
        currentLength -= (i + 1) * segmentLength;
    }

    return particles;
}

// 内存模式运行函数，用于与外部求解器集成
// 这个函数使用新的构造函数，直接传入选项参数，而不读取配置文件
void run_ichnos_memory_mode(boost::mpi::communicator &world,
                            ICHNOS::VelType vtype,
                            ICHNOS::XYZType xyztype,
                            ICHNOS::ParticleOptions popt,
                            ICHNOS::DomainOptions dopt,
                            const std::vector<ICHNOS::vec3> &inletBoundary, // 入口边界点
                            int numParticles,                               // 粒子数量
                            double zMin, double zMax)
{ // z 范围

    // 生成粒子
    std::vector<Particle> particles = generateParticlesAtInlet(inletBoundary, numParticles, zMin, zMax);

    // 使用新的内存模式构造函数创建选项对象
    ICHNOS::options OPT(world, vtype, xyztype, popt, dopt);

    if (OPT.Popt.Nthreads > 1 && world.size() > 1)
    {
        std::cout << "You cannot have both: number of threads and number of cores greater than 1 at the same time" << std::endl;
        return;
    }

    ICHNOS::Domain2D domain(OPT.Dopt);
    bool tf;

    switch (OPT.xyztype)
    {
    case ICHNOS::XYZType::CLOUD:
    {
        world.barrier();
        ICHNOS::XYZ_cloud XYZcloud(world);
        XYZcloud.runAsThread = OPT.Popt.RunAsThread;
        // 在内存模式下，假设数据已通过其他方式设置（需要添加 setCloudData 方法）
        tf = true; // 暂时设为 true，实际需要实现数据设置
        world.barrier();
        if (!tf)
        {
            return;
        }

        switch (OPT.velocityFieldType)
        {
        case ICHNOS::VelType::DETRM:
        {
            world.barrier();
            ICHNOS::CloudVel VF(world, XYZcloud);
            // VF.setVelocityData(velocityData); // 需要添加此方法
            tf = true; // 暂时设为 true
            world.barrier();
            if (!tf)
            {
                return;
            }
            VF.SetStepOptions(OPT.Popt.StepOpt);

            ICHNOS::ParticleTrace pt(world, VF, domain, OPT.Popt);
            world.barrier();
            if (world.rank() == 0)
                std::cout << "Tracing particles in memory mode..." << std::endl;
            pt.Trace();
            break;
        }
        }

    default:
        std::cout << "XYZ type not supported in memory mode" << std::endl;
        break;
    }
    }
}

int main(int argc, char *argv[])
{
    boost::mpi::environment env(argc, argv);
    boost::mpi::communicator world;

    if (world.rank() == 0)
    {
        std::time_t result = std::time(nullptr);
        std::cout << "Ichnos started at " << std::asctime(std::localtime(&result)) << std::endl;
        std::cout << "Ichnos will run using " << world.size() << " processors" << std::endl;
        std::cout << "Reading input data..." << std::endl;
    }

    ICHNOS::options OPT(world); // 创建选项参数
    if (!OPT.readInput(argc, argv))
        return 0;
    if (OPT.Popt.Nthreads > 1 && world.size() > 1)
    {
        std::cout << "You cannot have both: number of threads and number of cores greater than 1 at the same time" << std::endl;
        return 0;
    }

    if (OPT.gatherMode) // 表示程序是应从文件中读取粒子数据，还是进行粒子追踪操作。
    {
        ICHNOS::gather_particles(OPT);
    }
    else
    {
        ICHNOS::Domain2D domain(OPT.Dopt); // 创建入口粒子
        bool tf;
        switch (OPT.xyztype)
        {
        case ICHNOS::XYZType::CLOUD: // 选择云数据文件
        {
            world.barrier();
            ICHNOS::XYZ_cloud XYZcloud(world);
            XYZcloud.runAsThread = OPT.Popt.RunAsThread;
            tf = XYZcloud.readXYZdata(OPT.getVelFname());
            world.barrier();
            if (!tf)
            {
                return 0;
            }

            switch (OPT.velocityFieldType) // 选择速度数据文件
            {
            case ICHNOS::VelType::DETRM:
            {
                world.barrier();
                ICHNOS::CloudVel VF(world, XYZcloud);
                tf = VF.readVelocityField(OPT.getVelFname());
                world.barrier();
                if (!tf)
                {
                    return 0;
                }
                VF.SetStepOptions(OPT.Popt.StepOpt);

                ICHNOS::ParticleTrace pt(world, VF, domain, OPT.Popt); // 创建粒子追踪器
                world.barrier();
                if (world.rank() == 0)
                    std::cout << "Tracing particles..." << std::endl;
                pt.Trace();
                break;
            }
                // case ICHNOS::VelType::STOCH:
                // {
                //     world.barrier();
                //     ICHNOS::MarkovChainVelCloud MCV(world, XYZcloud);
                //     tf = MCV.readVelocityField(OPT.getVelFname());
                //     if (!tf){return 0;}
                //     world.barrier();
                //     OPT.Popt.StepOpt.nStepsTime =-1.0; // For the stochastic velocity the number of steps per time step doesn't make sense
                //     MCV.SetStepOptions(OPT.Popt.StepOpt);
                //     ICHNOS::ParticleTrace pt(world, MCV, domain, OPT.Popt);
                //     world.barrier();
                //     if (world.rank() == 0)
                //         std::cout << "Tracing particles..." << std::endl;
                //     pt.Trace();
                //     break;
                // }
                // case ICHNOS::VelType::RWPT:
                // {
                //     world.barrier();
                //     ICHNOS::CloudRWVel VF(world, XYZcloud);
                //     tf = VF.readVelocityField(OPT.getVelFname());
                //     if (!tf){return 0;}
                //     VF.SetStepOptions(OPT.Popt.StepOpt);
                //     OPT.Popt.UpdateStepSize = 0;
                //     ICHNOS::ParticleTrace pt(world, VF, domain, OPT.Popt);
                //     world.barrier();
                //     if (world.rank() == 0)
                //         std::cout << "Tracing particles..." << std::endl;
                //     pt.Trace();
                //     break;
                // }
            }
            break;
        }
            // case ICHNOS::XYZType::MESH2D:
            // {
            //     ICHNOS::XYZ_MESH2D XYZmesh(world);
            //     XYZmesh.runAsThread = OPT.Popt.RunAsThread;
            //     tf = XYZmesh.readXYZdata(OPT.getVelFname());
            //     world.barrier();
            //     if (!tf)
            //     {
            //         return 0;
            //     }
            //
            //     switch (OPT.velocityFieldType)
            //     {
            //     case ICHNOS::VelType::DETRM:
            //     {
            //         world.barrier();
            //         ICHNOS::Mesh2DVel VF(world, XYZmesh);
            //         tf = VF.readVelocityField(OPT.getVelFname());
            //         world.barrier();
            //         if (!tf)
            //         {
            //             return 0;
            //         }
            //         VF.SetStepOptions(OPT.Popt.StepOpt);
            //         XYZmesh.SetInterpType(VF.getInterpType());
            //
            //         ICHNOS::ParticleTrace pt(world, VF, domain, OPT.Popt);
            //         world.barrier();
            //         if (world.rank() == 0)
            //             std::cout << "Tracing particles..." << std::endl;
            //         pt.Trace();
            //         break;
            //     }
            //     case ICHNOS::VelType::STOCH:
            //     {
            //         world.barrier();
            //         ICHNOS::MarkovChainVelMESH2D MCV(world, XYZmesh);
            //         tf = MCV.readVelocityField(OPT.getVelFname());
            //         if (!tf)
            //         {
            //             return 0;
            //         }
            //         world.barrier();
            //         OPT.Popt.StepOpt.nStepsTime = -1.0; // For the stochastic velocity the number of steps per time step doesn't make sense
            //         MCV.SetStepOptions(OPT.Popt.StepOpt);
            //         ICHNOS::ParticleTrace pt(world, MCV, domain, OPT.Popt);
            //         world.barrier();
            //         if (world.rank() == 0)
            //             std::cout << "Tracing particles..." << std::endl;
            //         pt.Trace();
            //         break;
            //     }
            //     }
            //     break;
            // }
        }
    }

    // std::cout << world.rank() << " has " << VF.getCloudSize() << " points" << std::endl;
    world.barrier();
    if (world.rank() == 0)
    {
        std::time_t result = std::time(nullptr);
        std::cout << "Ichnos Finished at " << std::asctime(std::localtime(&result)) << std::endl;
    }

    return 0;
}
