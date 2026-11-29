# MuJoCoDroneCourse

## Demo

## Description

This repository contains a MuJoCo Course consisting of rings and a landing pad for a drone to pass through. There is also a controller for drone movements. The AI uses the gate positions to direct the controller and stops when the course is complete. 

## Controller Details

The cascaded PID controller uses custom built PID and PI-D classes along with a motor mixer to move the drone. 

## Course Details

The course consists of a series of rings. When a ring is crossed, it disappears, leaving the rest to be targeted. The course tests the drone controller's ability to quickly change direction and altitude. 

## Deterministic AI

The deterministic AI uses the exact position of the next ring and feeds it to the controller. Once all rings have been crossed, it uses the position of the lading pad as the final target. 

## Soft Actor Critic AI

The Soft Actor Critic (SAC) version is still being developed. It will use the camera and output a target for the controller used by the deterministic AI. 

## Acknowledgments & Licenses
* **MuJoCo** (Apache 2.0) — [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)(unmodified)
* **Skydio X2 Model** (Apache 2.0) — Adapted from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)(unmodified)
* **Gate Mesh:** Circle by Szymix, via https://www.printables.com/model/244485-circle/files, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* **Landing Pad Mesh:** Drone Base Landing place for DJI Mini or similar by klotzii, via https://www.printables.com/model/131207-drone-base-landing-place-for-dji-mini-or-similar/files, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

