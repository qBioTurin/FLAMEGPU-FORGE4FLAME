#ifndef _DEVICE_FUNCTIONS_CUH_
#define _DEVICE_FUNCTIONS_CUH_

#include "defines.h"

using namespace flamegpu;
using namespace std;

namespace device_functions {
    /**
     * Compare floating points.
    */
    FLAMEGPU_DEVICE_FUNCTION bool compare_double(const double a, const double b, const double epsilon) {
        return fabs(a - b) < epsilon;
    }

    /**
     * Generate a random number using the given RNG, distribution and parameters for pedestrians.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION double cuda_pedestrian_rng(DeviceAPI<MessageIn, MessageOut>* FLAMEGPU, unsigned short distribution_id, curandState *cuda_states, int type, short id, double a, double b, bool flow_time) {
        double random = (type == TRUNCATED_POSITIVE_NORMAL) ? curand_normal(&cuda_states[id]): curand_uniform(&cuda_states[id]);

        if(type == EXPONENTIAL && compare_double((double) random, 1.0f, 1e-10f)){
            do{
                random = curand_uniform(&cuda_states[id]);
            }while(compare_double((double) random, 1.0f, 1e-10f));
        }
        const double event_time_random = DISTRIBUTION(type, random, a, b);

        auto cuda_rng_offsets_pedestrian = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION>(CUDA_RNG_OFFSETS_PEDESTRIAN);
        cuda_rng_offsets_pedestrian[FLAMEGPU->template getVariable<short>(CONTACTS_ID)]++;

        return (flow_time && event_time_random < 1.0f) ? 1.0f: event_time_random;
    }

    /**
     * Generate a random number using the given RNG, distribution and parameters for rooms.
    */
    FLAMEGPU_DEVICE_FUNCTION double cuda_room_rng(DeviceAPI<MessageBucket, MessageBucket>* FLAMEGPU, unsigned short distribution_id, curandState *cuda_states, int type, short id, double a, double b, bool flow_time) {
        double random = (type == TRUNCATED_POSITIVE_NORMAL) ? curand_normal(&cuda_states[id]): curand_uniform(&cuda_states[id]);

        if(type == EXPONENTIAL && compare_double((double) random, 1.0f, 1e-10f)){
            do{
                random = curand_uniform(&cuda_states[id]);
            }while(compare_double((double) random, 1.0f, 1e-10f));
        }
        const double event_time_random = DISTRIBUTION(type, random, a, b);

        auto cuda_rng_offsets_room = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUM_ROOMS>(CUDA_RNG_OFFSETS_ROOM);
        cuda_rng_offsets_room[FLAMEGPU->getID()]++;

        return (flow_time && event_time_random < 1.0f) ? 1.0f: event_time_random;
    }

    /**
     * Generate a random offset inside rooms.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void generate_offset(DeviceAPI<MessageIn, MessageOut>* FLAMEGPU, float* jitter_x, float* jitter_z,  short new_target){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of generate_offset for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const float yaw = FLAMEGPU->environment.template getProperty<float, V>(NODE_YAW, new_target);
        const bool yaw_condition = compare_double(yaw, M_PI/2, 0.5f) || compare_double(yaw, 2*M_PI - M_PI/2, 0.5f);

        float length = FLAMEGPU->environment.template getProperty<float, V>(NODE_LENGTH, new_target);
        float width = FLAMEGPU->environment.template getProperty<float, V>(NODE_WIDTH, new_target);
        float offset_x, offset_z;

        offset_x = yaw_condition ? width: length;
        offset_z = yaw_condition ? length: width;

        *jitter_x = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_JITTER_X_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.25f, offset_x - 0.25f, false);
        *jitter_z = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_JITTER_Z_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.25f, offset_z - 0.25f, false);
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending of generate_offset for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

 /**
     * Find a room of free resources for an event, searching the nearest
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION short findFreeRoomForEventOfTypeAndArea(DeviceAPI<MessageBucket, MessageOut>* FLAMEGPU, float previous_separation, int type_room_event, int area_room_event, bool *available) {
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of findFreeRoomForEventOfTypeAndArea for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        short event_node;
        float min_separation = numeric_limits<float>::max();
        float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};
        //resources
        auto global_resources = FLAMEGPU->environment.template getMacroProperty<int, V>(GLOBAL_RESOURCES);
        auto global_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, V>(GLOBAL_RESOURCES_COUNTER);
        auto specific_resources = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES);
        auto specific_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES_COUNTER);

        do {
            // Searching the nearest room related to the event
            //to add the area

            float min_separation = numeric_limits<float>::max();
            event_node = -1;
            for(const auto& message: FLAMEGPU->message_in(type_room_event)) {

                const unsigned short near_agent_pos[3] = {message.template getVariable<unsigned short>(X), message.template getVariable<unsigned short>(Y), message.template getVariable<unsigned short>(Z)};
                int area_room = message.template getVariable<int>(AREA);

                float separation = abs(near_agent_pos[0] - agent_pos[0]) + abs(near_agent_pos[1] - agent_pos[1]) + abs(near_agent_pos[2] - agent_pos[2]);
                if(separation < min_separation && separation > previous_separation && area_room_event == area_room){
                    min_separation = separation;
                    event_node = message.template getVariable<short>(GRAPH_NODE);
                }

            }

            // Try getting the resources of the room
            if(event_node != -1){
                bool event_resources = false;
                int get_specific_resource = ++specific_resources_counter[agent_type][event_node];

                if(get_specific_resource <= specific_resources[agent_type][event_node]){

                    int get_global_resource = ++global_resources_counter[event_node];

                    if(get_global_resource <= global_resources[event_node]){
                        *available = true;
                        event_resources = true;
                    }
                    else {
                        --global_resources_counter[event_node];
                    }
                }

                if(!event_resources){
                    --specific_resources_counter[agent_type][event_node];
                    previous_separation = min_separation;
                }
            }
        }
        while(!*available && event_node != -1);

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending of findFreeRoomForEventOfTypeAndAre for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        return event_node;
    }

    /**
     * Find a room of free resources
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION short findFreeRoomOfTypeAndArea(DeviceAPI<MessageBucket, MessageOut>* FLAMEGPU, int flow, int random, int lenght_rooms, unsigned short* ward_indeces, bool *available) {
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of findFreeRoomOfTypeAndArea for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);

        int random_iterator = random;
        unsigned short final_target;

        auto global_resources = FLAMEGPU->environment.template getMacroProperty<int, V>(GLOBAL_RESOURCES);
        auto global_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, V>(GLOBAL_RESOURCES_COUNTER);
        auto specific_resources = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES);
        auto specific_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES_COUNTER);

        auto messages = FLAMEGPU->message_in(flow);
        bool room_resources = false;
        do {
            auto list_front = messages.begin();

            for(int i = 0; i < ward_indeces[random_iterator]; i++) list_front++;

            final_target = (*list_front).template getVariable<short>(GRAPH_NODE);

            // Try getting the resources of the room
            unsigned int get_specific_resource = ++specific_resources_counter[agent_type][final_target];
            room_resources = false;

            if(get_specific_resource <= specific_resources[agent_type][final_target]){
                int get_global_resource = ++global_resources_counter[final_target];

                if(get_global_resource <= global_resources[final_target]){
                    *available = true;
                    room_resources = true;
                }
                else{
                    --global_resources_counter[final_target];
                }
            }

            if(!room_resources) {
                --specific_resources_counter[agent_type][final_target];
                random_iterator = (random_iterator + 1) % lenght_rooms;
            }
        }
        while(!*available && random_iterator != random);

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending of findFreeRoomOfTypeAndArea for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        return final_target;
    }

    /**
     * Take the next destination inside the determined flow of the agent.
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION short take_new_destination_flow(DeviceAPI<MessageBucket, MessageOut> *FLAMEGPU, int *stay, const short start_node, bool *available, const bool identified = false, const unsigned short severity = MINOR){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of take_new_destination_flow for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        unsigned short flow_index = FLAMEGPU->template getVariable<unsigned short>(FLOW_INDEX) + 1;
        unsigned short week_day_flow = FLAMEGPU->template getVariable<unsigned short>(WEEK_DAY_FLOW);
        short final_target;

        const short start_node_type = FLAMEGPU->environment.template getProperty<short, V>(NODE_TYPE, start_node);
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const int agent_subtype = FLAMEGPU->template getVariable<int>(AGENT_SUBTYPE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);

        auto spawnrooms_areas_ids = FLAMEGPU->environment.template getMacroProperty<unsigned short, NUM_AREAS, NUM_SPAWNROOM + 1>(SPAWNROOMS_AREAS_IDS);
        auto env_flow = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW);
        auto env_flow_distr = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR);
        auto env_flow_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR_FIRSTPARAM);
        auto env_flow_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR_SECONDPARAM);
        auto env_flow_area = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_AREA);
        auto env_room_for_quarantine_type = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_ROOM_FOR_QUARANTINE_TYPE);
        auto env_room_for_quarantine_area = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_ROOM_FOR_QUARANTINE_AREA);

        // Resources
        auto global_resources = FLAMEGPU->environment.template getMacroProperty<int, V>(GLOBAL_RESOURCES);
        auto global_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, V>(GLOBAL_RESOURCES_COUNTER);
        auto specific_resources = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES);
        auto specific_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES_COUNTER);
        auto alternative_resources_area_det = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, V>(ALTERNATIVE_RESOURCES_AREA_DET);
        auto alternative_resources_type_det = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, V>(ALTERNATIVE_RESOURCES_TYPE_DET);

        const int flow = (int) env_flow[agent_type][agent_subtype][week_day_flow][flow_index];
        const int flow_area = (int) env_flow_area[agent_type][agent_subtype][week_day_flow][flow_index];

        FLAMEGPU->template setVariable<unsigned short>(FLOW_INDEX, flow_index);

        if(env_flow_distr[agent_type][agent_subtype][week_day_flow][flow_index] != -1)
            *stay = (unsigned int) cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_FLOW_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], env_flow_distr[agent_type][agent_subtype][week_day_flow][flow_index], contacts_id, (float) env_flow_distr_firstparam[agent_type][agent_subtype][week_day_flow][flow_index], (float) env_flow_distr_secondparam[agent_type][agent_subtype][week_day_flow][flow_index], true);

        unsigned short j = 0;
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);
        if((flow != SPAWNROOM && !identified) || (severity == MAJOR && (int) env_room_for_quarantine_type[day-1][agent_type][risk_class] != SPAWNROOM)){
            auto messages = FLAMEGPU->message_in(flow);
            int area = flow_area;

            if(severity == MAJOR){
                messages = FLAMEGPU->message_in((int) env_room_for_quarantine_type[day-1][agent_type][risk_class]);
                area = (int) env_room_for_quarantine_area[day-1][agent_type][risk_class];
            }

            unsigned short ward_indeces[SOLUTION_LENGTH];

            auto i = messages.begin();
            unsigned short k = 0;
            while(i != messages.end()){
                const int local_area = (*i).template getVariable<int>(AREA);

                if(local_area == area){
                    ward_indeces[j] = k;
                    j++;
                }

                i++;
                k++;
            }

            int random = 0;
            if(j > 0) {
                random = round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_TAKE_NEW_DESTINATION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, (float) (j-1), false));
                if(random < 0) random = 0;
                if(random >= j) random = j - 1;
            }
            int random_iterator = random;
            int lenght_rooms = j;
            unsigned int get_global_resource;
            unsigned int get_specific_resource;

            // If the agent is already waiting for a node (and not being redirected to quarantine), go for it
            if(FLAMEGPU->template getVariable<short>(NODE_WAITING_FOR) != -1 && !identified){
                final_target = FLAMEGPU->template getVariable<short>(NODE_WAITING_FOR);
                *available = true;
            }
            else if(j > 0) {
                auto list_front = messages.begin();

                for(int i = 0; i < ward_indeces[random]; i++) list_front++;

                if(list_front != messages.end()) {
                    final_target = (*list_front).template getVariable<short>(GRAPH_NODE);
                } else {
                    final_target = start_node;
                }
            }
            else {
                final_target = start_node;
            }

            if(severity == MINOR){
                if(alternative_resources_type_det[agent_type][final_target] == WAITINGROOM && FLAMEGPU->template getVariable<int>(WAITING_ROOM_FLAG) == OUTSIDE_WAITING_ROOM){
                    *available = true;

                    float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};
                    FLAMEGPU->template setVariable<short>(NODE_WAITING_FOR, final_target);
                    float min_separation = numeric_limits<float>::max();

                    for(const auto& message: FLAMEGPU->message_in(WAITINGROOM)) {
                        const unsigned short near_agent_pos[3] = {message.template getVariable<unsigned short>(X), message.template getVariable<unsigned short>(Y), message.template getVariable<unsigned short>(Z)};

                        float separation = abs(near_agent_pos[0] - agent_pos[0]) + abs(near_agent_pos[1] - agent_pos[1]) + abs(near_agent_pos[2] - agent_pos[2]);
                        if(separation < min_separation){
                            min_separation = separation;
                            final_target = message.template getVariable<short>(GRAPH_NODE);
                        }
                    }

                    FLAMEGPU->template setVariable<int>(WAITING_ROOM_FLAG, INSIDE_WAITING_ROOM);
                    FLAMEGPU->template setVariable<int>(ENTRY_EXIT_FLAG, STAYING_IN_WAITING_ROOM);
                    *stay = 2;

                }
                else if(alternative_resources_type_det[agent_type][final_target] == WAITINGROOM && FLAMEGPU->template getVariable<int>(WAITING_ROOM_FLAG) == INSIDE_WAITING_ROOM){

                    //The agent have waited in waiting room and now go to the right flux room
                    FLAMEGPU->template setVariable<int>(WAITING_ROOM_FLAG, OUTSIDE_WAITING_ROOM);
                    final_target = FLAMEGPU->template getVariable<short>(NODE_WAITING_FOR);
                    FLAMEGPU->template setVariable<short>(NODE_WAITING_FOR, -1);
                    *available = true;

                }
                else if(alternative_resources_type_det[agent_type][final_target] != WAITINGROOM){

                    // Try getting the resources of the room
                    get_specific_resource = ++specific_resources_counter[agent_type][final_target];

                    if(get_specific_resource <= specific_resources[agent_type][final_target]){

                        get_global_resource = ++global_resources_counter[final_target];
                        if(get_global_resource <= global_resources[final_target]){
                            *available = true;
                        } else {
                            get_global_resource = --global_resources_counter[final_target];
                        }
                    }

                    //if the initial room is not avaiable because the resources are over, explore the alternatives:
                    if(!*available){
                        get_specific_resource = --specific_resources_counter[agent_type][final_target];

                        //search another room of the same type and area
                        if(alternative_resources_area_det[agent_type][final_target] == area && alternative_resources_type_det[agent_type][final_target] == flow){
                            final_target = findFreeRoomOfTypeAndArea(FLAMEGPU, flow, random, lenght_rooms, ward_indeces, available);
                        }
                        //search another room of the alternative
                        else if(alternative_resources_area_det[agent_type][final_target] != area || alternative_resources_type_det[agent_type][final_target] != flow){

                            auto messages = FLAMEGPU->message_in(alternative_resources_type_det[agent_type][final_target]);

                            //different name and passing the right lenght rooms
                            unsigned short ward_indeces_alternative[SOLUTION_LENGTH];
                            unsigned short j_alt = 0;
                            unsigned short k_alt = 0;

                            auto i_alt = messages.begin();
                            while(i_alt != messages.end()){
                                const int local_area = (*i_alt).template getVariable<int>(AREA);

                                if(local_area == alternative_resources_area_det[agent_type][final_target]){
                                    ward_indeces_alternative[j_alt] = k_alt;
                                    j_alt++;
                                }
                                i_alt++;
                                k_alt++;
                            }

                            // SAFETY CHECK: Only search if at least one alternative room exists
                            if (j_alt > 0) {
                                int random_alt = round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_TAKE_NEW_DESTINATION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, (float)(j_alt - 1), false));
                                final_target = findFreeRoomOfTypeAndArea(FLAMEGPU, alternative_resources_type_det[agent_type][final_target], random_alt, j_alt, ward_indeces_alternative, available);
                            } else {
                                *available = false;
                            }
                        }
                    }
                }

                if(!*available || alternative_resources_type_det[agent_type][final_target] == -1){
                    *stay = 1;
                    final_target = start_node;
                    if(!CHECK_IS_SPAWNROOM(start_node) && start_node_type != WAITINGROOM) {
                        ++global_resources_counter[start_node];
                        ++specific_resources_counter[agent_type][start_node];
                    }
                }
            }
        }
        else{
            unsigned short spawnroom_area;

            if(identified){
                if(!(FLAMEGPU->template getVariable<unsigned char>(INIT))){
                    const float final_target_coordinates[3] = {FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 0), FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 1), FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 2)};

                    auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

                    final_target = (short) coord2index[(unsigned short)(final_target_coordinates[1]/YOFFSET)][(unsigned short)final_target_coordinates[2]][(unsigned short)final_target_coordinates[0]];
                }
                else{
                    int spawnrooms_areas[NUM_AREAS] = {-1};
                    unsigned short num_spawnrooms_areas = 0;

                    for(unsigned int area = 0; area < NUM_AREAS; ++area){
                        if(spawnrooms_areas_ids[area][0] > 0){
                            spawnrooms_areas[num_spawnrooms_areas] = area;
                            num_spawnrooms_areas++;
                        }
                    }

                    spawnroom_area = spawnrooms_areas[(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, (float) (num_spawnrooms_areas-1), false))];
                    final_target = (unsigned short) spawnrooms_areas_ids[spawnroom_area][(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 1.0f, (float) spawnrooms_areas_ids[spawnroom_area][0], false))];
                }
            }
            else{
                spawnroom_area = flow_area;
                final_target = (unsigned short) spawnrooms_areas_ids[spawnroom_area][(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 1.0f, (float) spawnrooms_areas_ids[spawnroom_area][0], false))];
            }
        }

        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 0, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, final_target));
        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 1, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDY, final_target));
        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 2, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, final_target));

        if(identified == IDENTIFIED)
            FLAMEGPU->template setVariable<int>(ROOM_FOR_QUARANTINE_INDEX, final_target);

        if((int) env_flow[agent_type][agent_subtype][week_day_flow][flow_index + 1] == -1 && CHECK_IS_SPAWNROOM(final_target))
            *stay = 1;

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending of take_new_destination_flow for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        return final_target;
    }

    /**
     * Find the shortest path between two nodes in the graph.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void a_star(DeviceAPI<MessageIn, MessageOut>* FLAMEGPU, const unsigned short start, const unsigned short goal, short* solution) {
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of a_star for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU-> getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        if(start >= V || goal >= V) {
            for(unsigned short i = 0; i < SOLUTION_LENGTH; ++i) solution[i] = -1;
            return;
        }

        short closedset[V];
        short openset[V][3];

        for (unsigned short i = 0; i < V; ++i) {
            closedset[i] = NOT_PRESENT;
            openset[i][0] = NOT_PRESENT;
            openset[i][1] = NOT_PRESENT;
            openset[i][2] = NOT_PRESENT;
        }

        float x_start = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, start);
        float x_goal = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, goal);
        float z_start = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, start);
        float z_goal = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, goal);

        //Initialize the starting node
        short initial_h = MANHATTAN_DISTANCE(x_start, x_goal, z_start, z_goal);
        openset[start][0] = initial_h;
        openset[start][1] = 0;
        openset[start][2] = STARTING_POINT;

        auto adjmatrix = FLAMEGPU->environment.template getMacroProperty<unsigned short, V, V>(ADJMATRIX);

        // Keep looping WHILE there are elements in the open set
        for(unsigned short n_open = 1; n_open;) {
            //1a. Identify next node to be expanded!
            short next_vertex = NOT_PRESENT;

            for(short i = 0, curr_f_cost; i < V; ++i) {
                if((curr_f_cost = openset[i][F_COST]) != NOT_PRESENT) {
                    if(next_vertex == NOT_PRESENT || curr_f_cost < openset[next_vertex][F_COST]) {
                        next_vertex = i;
                    }
                }
            }

            if(next_vertex == NOT_PRESENT) {
                for(unsigned short i = 0; i < SOLUTION_LENGTH; ++i) solution[i] = -1;
                return;
            }

            //1b. Pick the selected node and remove it from the openset
            short curr_node[3];
            curr_node[0] = openset[next_vertex][0];
            curr_node[1] = openset[next_vertex][1];
            curr_node[2] = openset[next_vertex][2];

            openset[next_vertex][0] = NOT_PRESENT;
            openset[next_vertex][1] = NOT_PRESENT;
            openset[next_vertex][2] = NOT_PRESENT;
            --n_open;


            //2. Check if it matches with the goal
            if(next_vertex == goal) {
                short backward_solution[SOLUTION_LENGTH], length = 0;

                closedset[next_vertex] = curr_node[PREV];

                for(short backtrack = closedset[next_vertex]; backtrack != STARTING_POINT; backtrack = closedset[backtrack])
                    backward_solution[length++] = backtrack;

                for(unsigned short i = 0, j = length - 1; i < length; ++i, --j){
                    solution[i] = backward_solution[j];
                }
                solution[length] = goal;
                for(unsigned short i = length+1; i < SOLUTION_LENGTH; ++i)
                    solution[i] = -1;

#if defined(DEBUG) && !defined(ENSEMBLE)
            printf("5,%d,%d,Ending of a_star for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU-> getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
                return;
            }

            //3. Check if it is already visited (is it in the closedset?)
            if(closedset[next_vertex] == NOT_PRESENT) {
                short curr_x = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, next_vertex), curr_z = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, next_vertex);
                //4. Add each unvisited neighbor of the current node to the openset
                for(unsigned short i = 0; i < V; ++i) {
                    unsigned short we = adjmatrix[i][next_vertex];
                    // Foreach unvisited neighbor
                    if(we > 0 && closedset[i] == NOT_PRESENT) {
                        short new_g = curr_node[G_COST] + we;
                        short g_cost_neighbor = openset[i][G_COST];
                        /* A new node is added to the open set if
                        it not present yet in the openset,
                        or if the new cost is less than the current present in the openset.  */
                        bool first_time = g_cost_neighbor == NOT_PRESENT,
                            not_new_but_interesting = new_g < g_cost_neighbor;

                        //If it is the first time, the node is added to the openset and the number of elements is ++increased
                        if((first_time && ++n_open) || not_new_but_interesting) {
                            // Add new node or replace node in openset estimating f(n)
                            float x_coord_i = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, i);
                            float z_coord_i = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, i);
                            openset[i][0] = new_g + MANHATTAN_DISTANCE(x_coord_i, x_goal, z_coord_i, z_goal);
                            openset[i][1] = new_g;
                            openset[i][2] = next_vertex;
                        }
                    }
                }

                closedset[next_vertex] = curr_node[PREV];
            }
        }

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending of a_star for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU-> getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Update agent intermediate and final targets.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void update_targets(DeviceAPI<MessageIn, MessageOut>* FLAMEGPU, short* new_targets, unsigned short *target_index, const bool clean, const int stay) {
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of update_targets for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        auto intermediate_target_x = FLAMEGPU->environment.template getMacroProperty<float, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(INTERMEDIATE_TARGET_X);
        auto intermediate_target_y = FLAMEGPU->environment.template getMacroProperty<float, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(INTERMEDIATE_TARGET_Y);
        auto intermediate_target_z = FLAMEGPU->environment.template getMacroProperty<float, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(INTERMEDIATE_TARGET_Z);
        auto stay_matrix = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(STAY);
        auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const unsigned short next_index = FLAMEGPU->template getVariable<unsigned short>(NEXT_INDEX);

        float new_target_x, new_target_y, new_target_z;

        if(clean){
            if(next_index != *target_index){
                *target_index = (next_index + 1) % SOLUTION_LENGTH;
            }
        }

        short i = 1;
        while(i < SOLUTION_LENGTH && new_targets[i] != -1){
            const short previous_node = new_targets[i - 1];
            const short current_node = new_targets[i];
            const short previous_type =
                FLAMEGPU->environment.template getProperty<short, V>(
                    NODE_TYPE, previous_node
                );
            const short current_type =
                FLAMEGPU->environment.template getProperty<short, V>(
                    NODE_TYPE, current_node
                );

            if (
                (previous_type == SPAWNROOM && current_type == DOOR) ||
                (previous_type == DOOR && current_type == SPAWNROOM)
            ) {
                const short spawn = previous_type == SPAWNROOM
                    ? previous_node
                    : current_node;
                const short door = current_type == DOOR
                    ? current_node
                    : previous_node;
                const int door_x =
                    FLAMEGPU->environment.template getProperty<unsigned short, V>(
                        INDEX2COORDX, door
                    );
                const int door_z =
                    FLAMEGPU->environment.template getProperty<unsigned short, V>(
                        INDEX2COORDZ, door
                    );
                const int floor =
                    FLAMEGPU->environment.template getProperty<unsigned short, V>(
                        INDEX2COORDY, door
                    ) / YOFFSET;
                const float yaw =
                    FLAMEGPU->environment.template getProperty<float, V>(
                        NODE_YAW, spawn
                    );
                int inside_x = door_x;
                int inside_z = door_z;

                if (compare_double(yaw, M_PI / 2, 0.5f)) {
                    ++inside_x;
                } else if (compare_double(yaw, M_PI, 0.5f)) {
                    ++inside_z;
                } else if (compare_double(yaw, 3 * M_PI / 2, 0.5f)) {
                    --inside_x;
                } else {
                    --inside_z;
                }

                if (
                    floor >= 0 && floor < FLOORS &&
                    inside_x >= 0 && inside_x < ENV_DIM_X &&
                    inside_z >= 0 && inside_z < ENV_DIM_Z &&
                    static_cast<short>(coord2index[floor][inside_z][inside_x]) == spawn
                ) {
                    intermediate_target_x[contacts_id][*target_index].exchange(
                        inside_x + 0.5f
                    );
                    intermediate_target_y[contacts_id][*target_index].exchange(
                        FLAMEGPU->environment.template getProperty<unsigned short, V>(
                            INDEX2COORDY, spawn
                        )
                    );
                    intermediate_target_z[contacts_id][*target_index].exchange(
                        inside_z + 0.5f
                    );
                    stay_matrix[contacts_id][*target_index].exchange(0);
                    *target_index = (*target_index + 1) % SOLUTION_LENGTH;
                }
            }

            float jitter_x = 0.0f;
            float jitter_z = 0.0f;

            // Generate a random offset
            if(i+1 < SOLUTION_LENGTH && new_targets[i+1] == -1){
                generate_offset(FLAMEGPU, &jitter_x, &jitter_z, new_targets[i]);
            }

            float x = FLAMEGPU->environment.template getProperty<float, V>(NODE_X, new_targets[i]);
            float z = FLAMEGPU->environment.template getProperty<float, V>(NODE_Z, new_targets[i]);

            new_target_x = x + jitter_x;
            new_target_y = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDY, new_targets[i]);
            new_target_z = z + jitter_z;

            if (i + 1 < SOLUTION_LENGTH && new_targets[i+1] != -1 &&
                FLAMEGPU->environment.template getProperty<short, V>(NODE_TYPE, new_targets[i]) == DOOR) {
                const short door = new_targets[i];
                const short room = new_targets[i+1];
                const short room_type = FLAMEGPU->environment.template getProperty<short, V>(NODE_TYPE, room);
                if (room_type != DOOR && room_type != CPOINT) {
                    const int door_x = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, door);
                    const int door_z = FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, door);
                    const int floor = static_cast<int>(new_target_y) / YOFFSET;
                    const float yaw = FLAMEGPU->environment.template getProperty<float, V>(NODE_YAW, room);
                    int inside_x = door_x;
                    int inside_z = door_z;
                    if (compare_double(yaw, M_PI / 2, 0.5f)) {
                        ++inside_x;
                    } else if (compare_double(yaw, M_PI, 0.5f)) {
                        ++inside_z;
                    } else if (compare_double(yaw, 3 * M_PI / 2, 0.5f)) {
                        --inside_x;
                    } else {
                        --inside_z;
                    }

                    if (floor >= 0 && floor < FLOORS &&
                        door_x >= 0 && door_x < ENV_DIM_X && door_z >= 0 && door_z < ENV_DIM_Z &&
                        inside_x >= 0 && inside_x < ENV_DIM_X && inside_z >= 0 && inside_z < ENV_DIM_Z &&
                        static_cast<short>(coord2index[floor][door_z][door_x]) == door &&
                        static_cast<short>(coord2index[floor][inside_z][inside_x]) == room) {
                        new_target_x = inside_x + 0.5f;
                        new_target_z = inside_z + 0.5f;
                    }
                }
            }

            intermediate_target_x[contacts_id][*target_index].exchange(new_target_x);
            intermediate_target_y[contacts_id][*target_index].exchange(new_target_y);
            intermediate_target_z[contacts_id][*target_index].exchange(new_target_z);

            if (clean || i > 1) {
                stay_matrix[contacts_id][*target_index].exchange(0);
            }

            *target_index = (*target_index + 1) % SOLUTION_LENGTH;

            ++i;
        }

        stay_matrix[contacts_id][*target_index].exchange(stay);
        FLAMEGPU->template setVariable<unsigned short>(TARGET_INDEX, *target_index);

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending update_targets for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Update agent's flow for the next day in which the agent will enter in the environment.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void update_flow(DeviceAPI<MessageIn, MessageOut> *FLAMEGPU, const bool quarantine){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of update_flow for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const int agent_subtype = FLAMEGPU->template getVariable<int>(AGENT_SUBTYPE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const unsigned short target_index = FLAMEGPU->template getVariable<unsigned short>(TARGET_INDEX);
        const unsigned short identified = FLAMEGPU->template getVariable<unsigned short>(IDENTIFIED_INFECTED);

        auto stay_matrix = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(STAY);
        auto env_flow = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW);
        auto env_flow_distr = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR);
        auto env_flow_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR_FIRSTPARAM);
        auto env_flow_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, FLOW_LENGTH>(ENV_FLOW_DISTR_SECONDPARAM);
        auto env_hours_schedule = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, HOURS_SCHEDULE_LENGTH>(ENV_HOURS_SCHEDULE);

        unsigned short entry_time_index = FLAMEGPU->template getVariable<unsigned short>(ENTRY_TIME_INDEX) + 1;
        unsigned short week_day_flow = FLAMEGPU->template getVariable<unsigned short>(WEEK_DAY_FLOW);
        unsigned short empty_days;
        int start_step;

        if((int) env_hours_schedule[agent_type][agent_subtype][week_day_flow][2 * entry_time_index] == 0 || quarantine){
            entry_time_index = 0;
            week_day_flow = (week_day_flow + 1) % DAYS_IN_A_WEEK;

            empty_days = 0;
            while((int) env_flow[agent_type][agent_subtype][week_day_flow][0] == -1){
                empty_days++;
                week_day_flow = (week_day_flow + 1) % DAYS_IN_A_WEEK;
            }

            start_step = (int) env_hours_schedule[agent_type][agent_subtype][week_day_flow][0];
        }
        else{
            start_step = ((int) env_hours_schedule[agent_type][agent_subtype][week_day_flow][2 * entry_time_index] - ((FLAMEGPU->getStepCounter() + START_STEP_TIME) % STEPS_IN_A_DAY));
            start_step = start_step < 1 ? 1: start_step;
        }

        if(entry_time_index == 0){
            unsigned int stay_flow_index_0 = (unsigned int) cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_FLOW_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], env_flow_distr[agent_type][agent_subtype][week_day_flow][0], contacts_id, (float) env_flow_distr_firstparam[agent_type][agent_subtype][week_day_flow][0], (float) env_flow_distr_secondparam[agent_type][agent_subtype][week_day_flow][0], true);
            stay_matrix[contacts_id][target_index].exchange((unsigned int) (empty_days * STEPS_IN_A_DAY + (STEPS_IN_A_DAY - ((FLAMEGPU->getStepCounter() + START_STEP_TIME) % STEPS_IN_A_DAY)) + start_step + stay_flow_index_0));
            FLAMEGPU->template setVariable<unsigned short>(FLOW_INDEX, 0);
        }
        else{
            stay_matrix[contacts_id][target_index].exchange((unsigned int) start_step);
        }

        FLAMEGPU->template setVariable<unsigned short>(ENTRY_TIME_INDEX, entry_time_index);
        FLAMEGPU->template setVariable<unsigned short>(WEEK_DAY_FLOW, week_day_flow);
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending update_flow for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void put_in_quarantine(DeviceAPI<MessageBucket, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning put_in_quarantine for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);

        auto stay_matrix = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(STAY);
        auto env_quarantine_days_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_DAYS_DISTR);
        auto env_quarantine_days_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_DAYS_DISTR_FIRSTPARAM);
        auto env_quarantine_days_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_DAYS_DISTR_SECONDPARAM);
        auto env_quarantine_swab_days_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_DAYS_DISTR);
        auto env_quarantine_swab_days_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_DAYS_DISTR_FIRSTPARAM);
        auto env_quarantine_swab_days_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_DAYS_DISTR_SECONDPARAM);

        unsigned short quarantine = FLAMEGPU->template getVariable<unsigned short>(QUARANTINE);
        unsigned short identified_bool = FLAMEGPU->template getVariable<unsigned short>(IDENTIFIED_INFECTED);
        unsigned short severity = FLAMEGPU->template getVariable<unsigned short>(SEVERITY);
        unsigned short target_index = FLAMEGPU->template getVariable<unsigned short>(TARGET_INDEX);
        bool already_in_quarantine = quarantine > 0;

        quarantine = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_QUARANTINE_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], (int) env_quarantine_days_distr[day-1][agent_type][risk_class], contacts_id, (float) env_quarantine_days_distr_firstparam[day-1][agent_type][risk_class], (float) env_quarantine_days_distr_secondparam[day-1][agent_type][risk_class], true);
        FLAMEGPU->template setVariable<unsigned short>(QUARANTINE, quarantine);

        int stay = 1;

        auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

        const float final_target[3] = {FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 0), FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 1), FLAMEGPU->template getVariable<float, 3>(FINAL_TARGET, 2)};
        const unsigned short agent_with_a_rate = FLAMEGPU->template getVariable<unsigned short>(AGENT_WITH_A_RATE);

        stay_matrix[contacts_id][target_index].exchange(0);

        auto global_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, V>(GLOBAL_RESOURCES_COUNTER);
        auto specific_resources_counter = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUMBER_OF_AGENTS_TYPES, V>(SPECIFIC_RESOURCES_COUNTER);

        if(!already_in_quarantine){
            const short start_node = coord2index[(unsigned short)(final_target[1]/YOFFSET)][(unsigned short)final_target[2]][(unsigned short)final_target[0]];
            const short start_node_type = FLAMEGPU->environment.template getProperty<short, V>(NODE_TYPE, start_node);

            if(!CHECK_IS_SPAWNROOM(start_node) && start_node_type != WAITINGROOM){
                --global_resources_counter[start_node];
                --specific_resources_counter[agent_type][start_node];
            }

            // Clean up waiting room state and release any already-reserved target room slot
            if(FLAMEGPU->template getVariable<int>(WAITING_ROOM_FLAG) == INSIDE_WAITING_ROOM){
                const short node_waiting_for = FLAMEGPU->template getVariable<short>(NODE_WAITING_FOR);
                if(FLAMEGPU->template getVariable<int>(ENTRY_EXIT_FLAG) == EXITING_FROM_WAITING_ROOM && node_waiting_for != -1){
                    --global_resources_counter[node_waiting_for];
                    --specific_resources_counter[agent_type][node_waiting_for];
                    FLAMEGPU->template setVariable<int>(WAITING_ROOM_FLAG, OUTSIDE_WAITING_ROOM);
                }
                else{
                    // Defer one step to waitingInWaitingRoom (-1 sentinel) to catch and release any in-flight queue_message
                    FLAMEGPU->template setVariable<int>(WAITING_ROOM_FLAG, -1);
                }
                FLAMEGPU->template setVariable<int>(ENTRY_EXIT_FLAG, STAYING_IN_WAITING_ROOM);
                FLAMEGPU->template setVariable<short>(NODE_WAITING_FOR, -1);
                FLAMEGPU->template setVariable<int>(WAITING_ROOM_TIME, 0);
            }

            // Release active random event room resource if quarantined mid-event
            if(FLAMEGPU->template getVariable<unsigned char>(IN_AN_EVENT) == 1){
                const short event_node = FLAMEGPU->template getVariable<short>(ACTUAL_EVENT_NODE);
                if(event_node != -1){
                    --global_resources_counter[event_node];
                    --specific_resources_counter[agent_type][event_node];
                }
                FLAMEGPU->template setVariable<short>(ACTUAL_EVENT_NODE, -1);
                FLAMEGPU->template setVariable<short>(REQUESTED_SUPPORT_EVENT_WITH_FLOW, -1);
            }
            FLAMEGPU->template setVariable<unsigned char>(IN_AN_EVENT, 0);

            // Reset supporter state if a support agent is quarantined while supporting/en-route
            if(FLAMEGPU->template getVariable<short>(REQUESTED_SUPPORT) == -1){
                FLAMEGPU->template setVariable<short>(CURRENTLY_SUPPORTED, -1);
                FLAMEGPU->template setVariable<short>(ON_THE_WAY_TO_SUPPORT, -1);
            }

            bool available = false;
            const short quarantine_node = take_new_destination_flow(FLAMEGPU, &stay, start_node, &available, identified_bool, severity);

            auto counters = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUM_COUNTERS>(COUNTERS);
            auto spawnrooms_areas_ids = FLAMEGPU->environment.template getMacroProperty<unsigned short, NUM_AREAS, NUM_SPAWNROOM + 1>(SPAWNROOMS_AREAS_IDS);

            if(!CHECK_IS_SPAWNROOM(quarantine_node) && !FLAMEGPU->template getVariable<unsigned char>(INIT)){
                FLAMEGPU->template setVariable<unsigned char>(INIT, 1);

                int spawnrooms_areas[NUM_AREAS] = {-1};
                unsigned short num_spawnrooms_areas = 0;

                for(unsigned int area = 0; area < NUM_AREAS; ++area){
                    if(spawnrooms_areas_ids[area][0] > 0){
                        spawnrooms_areas[num_spawnrooms_areas] = area;
                        num_spawnrooms_areas++;
                    }
                }

                unsigned short random_area = spawnrooms_areas[(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, (float) (num_spawnrooms_areas-1), false))];
                unsigned short extern_node =  (unsigned short) spawnrooms_areas_ids[random_area][(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 1.0f, (float) spawnrooms_areas_ids[random_area][0], false))];
                unsigned short spawnroom_id = GET_SPAWNROOM_ID_FOR_VECTORS(extern_node);

                float x = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_OFFSET_X_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, FLAMEGPU->environment.template getProperty<float, NUM_SPAWNROOM * 4>(EXTERN_RANGES, spawnroom_id * 2), FLAMEGPU->environment.template getProperty<float, NUM_SPAWNROOM * 4>(EXTERN_RANGES, (spawnroom_id * 2) + 1), false);
                float y = FLAMEGPU->environment.template getProperty<unsigned short, NUM_SPAWNROOM + 1>(ENTRANCE_Y_COORDS, spawnroom_id);
                float z = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_OFFSET_Z_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, FLAMEGPU->environment.template getProperty<float, NUM_SPAWNROOM * 4>(EXTERN_RANGES, (spawnroom_id * 2) + 2 * NUM_SPAWNROOM), FLAMEGPU->environment.template getProperty<float, NUM_SPAWNROOM * 4>(EXTERN_RANGES, (spawnroom_id * 2) + 2 * NUM_SPAWNROOM + 1), false);

                FLAMEGPU->template setVariable<float>(X, x);
                FLAMEGPU->template setVariable<float>(Y, y);
                FLAMEGPU->template setVariable<float>(Z, z);

                FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 0, x);
                FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 1, y);
                FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 2, z);
            }

            short solution_start_quarantine[SOLUTION_LENGTH] = {-1};

            a_star(FLAMEGPU, start_node, quarantine_node, solution_start_quarantine);

            update_targets(FLAMEGPU, solution_start_quarantine, &target_index, false, quarantine * STEPS_IN_A_DAY);

            counters[AGENTS_IN_QUARANTINE]++;
        }
        else{
            stay_matrix[contacts_id][target_index].exchange(quarantine * STEPS_IN_A_DAY);
        }

        if(agent_with_a_rate)
            FLAMEGPU->template setVariable<unsigned short>(FLOW_INDEX, 0);

        if((int) env_quarantine_swab_days_distr[day-1][agent_type][risk_class] != NO_SWAB){
            int swab_steps = round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_QUARANTINE_SWAB_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], (int) env_quarantine_swab_days_distr[day-1][agent_type][risk_class], contacts_id, (float) (STEPS_IN_A_DAY * env_quarantine_swab_days_distr_firstparam[day-1][agent_type][risk_class]), (float) (STEPS_IN_A_DAY * env_quarantine_swab_days_distr_secondparam[day-1][agent_type][risk_class]), true));
            FLAMEGPU->template setVariable<int>(SWAB_STEPS, swab_steps);
        }

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending put_in_quarantine for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Make a swab to the agent and handle quarantine.
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void swab(DeviceAPI<MessageBucket, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning swab for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const unsigned int disease_state = FLAMEGPU->template getVariable<unsigned int>(DISEASE_STATE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);

        auto stay_matrix = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(STAY);
        auto env_swab_sensitivity = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_SENSITIVITY);
        auto env_swab_specificity = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_SPECIFICITY);
        auto env_swab_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR);
        auto env_swab_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR_FIRSTPARAM);
        auto env_swab_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR_SECONDPARAM);
        auto env_quarantine_days_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_DAYS_DISTR);
        auto env_quarantine_swab_sensitivity = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_SENSITIVITY);
        auto env_quarantine_swab_specificity = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_SPECIFICITY);
        auto counters = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUM_COUNTERS>(COUNTERS);

        unsigned short identified_bool = FLAMEGPU->template getVariable<unsigned short>(IDENTIFIED_INFECTED);
        unsigned short quarantine = FLAMEGPU->template getVariable<unsigned short>(QUARANTINE);
        unsigned short severity = FLAMEGPU->template getVariable<unsigned short>(SEVERITY);
        unsigned short target_index = FLAMEGPU->template getVariable<unsigned short>(TARGET_INDEX);
        bool already_in_quarantine = quarantine > 0;

        if(disease_state == INFECTED){
            const float sensitivity_swab = already_in_quarantine ? (float) env_quarantine_swab_sensitivity[day-1][agent_type][risk_class]: (float) env_swab_sensitivity[day-1][agent_type];
            float random_sensitivity = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);

            if(random_sensitivity < sensitivity_swab){
                // True positive
                if(!already_in_quarantine){
                    const float severity_covid = FLAMEGPU->environment.template getProperty<float, RISK_CLASSES + 1>(VIRUS_SEVERITY, risk_class);

                    float random_severity = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);

                    if(random_severity < severity_covid)
                        severity = MAJOR;
                }
                identified_bool = IDENTIFIED;
            }
            else{
                // False negative if random_sensitivity is greater (>) than sensitivity_swab
                identified_bool = NOT_IDENTIFIED;
            }
        }
        else {
            // False positive
            const float specificity_swab = already_in_quarantine ? (float) env_quarantine_swab_specificity[day-1][agent_type][risk_class]: (float) env_swab_specificity[day-1][agent_type];
            float random_specificity = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);

            if(random_specificity >= specificity_swab){
                identified_bool = IDENTIFIED;
            }
            else{
                // True negative if random_specificity less or equal (<=) than specificity_swab
                identified_bool = NOT_IDENTIFIED;
            }
        }

        FLAMEGPU->template setVariable<unsigned short>(IDENTIFIED_INFECTED, identified_bool);
        FLAMEGPU->template setVariable<unsigned short>(SEVERITY, severity);

        counters[SWABS]++;

        FLAMEGPU->template setVariable<int>(SWAB_STEPS, 0);

        // Now the agent could has been identified as infected
        if(identified_bool == IDENTIFIED){
            /**
             * Identified (True or False Positive), we have different cases:
             *  - No quarantine: do nothing
             *  - Quarantine and no swab during quarantine: put the agent in quarantine in the given room for n days
             *                                              (where n is generated using the selected distribution and parameters).
             *  - Quarantine and swab during quarantine: put the agent in quarantine in the given room for n days
             *                                           (where n is generated using the selected distribution and parameters) and
             *                                           make a swab every m days (where m is generated using the selected distribution
             *                                           and parameters). A Negative swab will allow the agent to exit from the quarantine.
             */
            if((int) env_quarantine_days_distr[day-1][agent_type][risk_class] != NO_QUARANTINE){
                put_in_quarantine(FLAMEGPU);
            }
        }
        else{
            // Not identified (True or False Negative): the agent exits from quarantine
            if(already_in_quarantine){
                stay_matrix[contacts_id][target_index].exchange(1);
            }
            else{
                if((int) env_swab_distr[day-1][agent_type] != NO_SWAB){
                    int swab_steps = round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_SWAB_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], (int) env_swab_distr[day-1][agent_type], contacts_id, (float) (STEPS_IN_A_DAY * env_swab_distr_firstparam[day-1][agent_type]), (float) (STEPS_IN_A_DAY * env_swab_distr_secondparam[day-1][agent_type]), true));
                    FLAMEGPU->template setVariable<int>(SWAB_STEPS, swab_steps);
                }
            }
        }

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending swab for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * The agent exits from quarantine.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void exit_from_quarantine(DeviceAPI<MessageIn, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning exit_from_quarantine for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const unsigned short agent_with_a_rate = FLAMEGPU->template getVariable<unsigned short>(AGENT_WITH_A_RATE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const int agent_subtype = FLAMEGPU->template getVariable<int>(AGENT_SUBTYPE);
        const int quarantine_node = FLAMEGPU->template getVariable<int>(ROOM_FOR_QUARANTINE_INDEX);

        short solution_quarantine_extern[SOLUTION_LENGTH] = {-1};
        unsigned short target_index = FLAMEGPU->template getVariable<unsigned short>(TARGET_INDEX);

        auto spawnrooms_areas_ids = FLAMEGPU->environment.template getMacroProperty<unsigned short, NUM_AREAS, NUM_SPAWNROOM + 1>(SPAWNROOMS_AREAS_IDS);
        auto stay_matrix = FLAMEGPU->environment.template getMacroProperty<unsigned int, TOTAL_AGENTS_ESTIMATION, SOLUTION_LENGTH>(STAY);
        auto env_hours_schedule = FLAMEGPU->environment.template getMacroProperty<int, NUMBER_OF_AGENTS_TYPES, NUMBER_OF_AGENTS_SUBTYPES, DAYS_IN_A_WEEK, HOURS_SCHEDULE_LENGTH>(ENV_HOURS_SCHEDULE);
        auto env_swab_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR);
        auto env_swab_distr_firstparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR_FIRSTPARAM);
        auto env_swab_distr_secondparam = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR_SECONDPARAM);
        auto counters = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUM_COUNTERS>(COUNTERS);
        auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

        FLAMEGPU->template setVariable<unsigned short>(SEVERITY, MINOR);
        FLAMEGPU->template setVariable<int>(SWAB_STEPS, 0);
        FLAMEGPU->template setVariable<int>(ROOM_FOR_QUARANTINE_INDEX, -1);
        FLAMEGPU->template setVariable<unsigned short>(QUARANTINE, 0);
        FLAMEGPU->template setVariable<unsigned short>(IDENTIFIED_INFECTED, NOT_IDENTIFIED);
        FLAMEGPU->template setVariable<int>(WAITING_ROOM_FLAG, OUTSIDE_WAITING_ROOM);
        FLAMEGPU->template setVariable<int>(ENTRY_EXIT_FLAG, STAYING_IN_WAITING_ROOM);
        FLAMEGPU->template setVariable<short>(NODE_WAITING_FOR, -1);
        FLAMEGPU->template setVariable<int>(WAITING_ROOM_TIME, 0);
        FLAMEGPU->template setVariable<unsigned char>(IN_AN_EVENT, 0);
        FLAMEGPU->template setVariable<short>(ACTUAL_EVENT_NODE, -1);

        int spawnrooms_areas[NUM_AREAS] = {-1};
        unsigned short num_spawnrooms_areas = 0;

        for(unsigned int area = 0; area < NUM_AREAS; ++area){
            if(spawnrooms_areas_ids[area][0] > 0){
                spawnrooms_areas[num_spawnrooms_areas] = area;
                num_spawnrooms_areas++;
            }
        }

        unsigned short random_area = spawnrooms_areas[(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, (float) (num_spawnrooms_areas-1), false))];
        unsigned short extern_node =  (unsigned short) spawnrooms_areas_ids[random_area][(unsigned short) (cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 1.0f, (float) spawnrooms_areas_ids[random_area][0], false))];

        a_star(FLAMEGPU, quarantine_node, extern_node, solution_quarantine_extern);

        if(!agent_with_a_rate){
            if(!CHECK_IS_SPAWNROOM(quarantine_node))
                update_targets(FLAMEGPU, solution_quarantine_extern, &target_index, false, 1);

            update_flow(FLAMEGPU, true);
        }
        else{
            unsigned short week_day = (FLAMEGPU->environment.template getProperty<unsigned short>(WEEK_DAY) + 1) % DAYS_IN_A_WEEK;

            unsigned short empty_days = 0;
            unsigned short agent_index = week_day;
            while((int) env_hours_schedule[agent_type][agent_subtype][agent_index][1] - (int) env_hours_schedule[agent_type][agent_subtype][agent_index][0] == 0){
                empty_days++;
                agent_index = (agent_index + 1) % DAYS_IN_A_WEEK;
            }

            const unsigned short start_step = (unsigned short) cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_HOURS_SCHEDULE_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, (float) env_hours_schedule[agent_type][agent_subtype][agent_index][0], (float) env_hours_schedule[agent_type][agent_subtype][agent_index][1], true);

            int stay_spawnroom = (STEPS_IN_A_DAY - ((FLAMEGPU->getStepCounter() + START_STEP_TIME) % STEPS_IN_A_DAY)) + start_step;

            if(!CHECK_IS_SPAWNROOM(quarantine_node))
                update_targets(FLAMEGPU, solution_quarantine_extern, &target_index, false, stay_spawnroom);
            else
                stay_matrix[contacts_id][target_index].exchange(stay_spawnroom);
        }

        if((int) env_swab_distr[day-1][agent_type] != NO_SWAB){
            int swab_steps = round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_SWAB_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], (int) env_swab_distr[day-1][agent_type], contacts_id, (float) (STEPS_IN_A_DAY * env_swab_distr_firstparam[day-1][agent_type]), (float) (STEPS_IN_A_DAY * env_swab_distr_secondparam[day-1][agent_type]), true));
            FLAMEGPU->template setVariable<int>(SWAB_STEPS, swab_steps);
        }

        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 0, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDX, extern_node));
        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 1, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDY, extern_node));
        FLAMEGPU->template setVariable<float, 3>(FINAL_TARGET, 2, FLAMEGPU->environment.template getProperty<unsigned short, V>(INDEX2COORDZ, extern_node));

        float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};

        if(agent_pos[1] == INVISIBLE_AGENT_Y)
            printf("0,%d,%d,%d,%d,%f,%f,%f,%d,-1\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], INVISIBLE_AGENT_Y, agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE));
        else
            printf("0,%d,%d,%d,%d,%f,%f,%f,%d,%d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], agent_pos[1], agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE), (short) coord2index[(unsigned short)(agent_pos[1]/YOFFSET)][(unsigned short)agent_pos[2]][(unsigned short)agent_pos[0]]);

        if(!CHECK_IS_SPAWNROOM(quarantine_node))
            FLAMEGPU->template setVariable<unsigned short>(JUST_EXITED_FROM_QUARANTINE, 1);

        counters[AGENTS_IN_QUARANTINE]--;
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending exit_from_quarantine for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Handle internal screening.
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void screening(DeviceAPI<MessageBucket, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning screening for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const unsigned short identified_bool = FLAMEGPU->template getVariable<unsigned short>(IDENTIFIED_INFECTED);
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        auto env_swab_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_SWAB_DISTR);
        auto env_quarantine_swab_days_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_SWAB_DAYS_DISTR);
        auto env_quarantine_days_distr = FLAMEGPU->environment.template getMacroProperty<int, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1, RISK_CLASSES>(ENV_QUARANTINE_DAYS_DISTR);

        int swab_steps = FLAMEGPU->template getVariable<int>(SWAB_STEPS);
        swab_steps = swab_steps - 1;

        if(((int) env_swab_distr[day-1][agent_type] != NO_SWAB || (int) env_quarantine_swab_days_distr[day-1][agent_type][risk_class] != NO_QUARANTINE_SWAB) && swab_steps >= 0){

             if(swab_steps){
                 FLAMEGPU->template setVariable<int>(SWAB_STEPS, swab_steps);
             }
             else{
                const bool in_quarantine_with_swab = FLAMEGPU->template getVariable<unsigned short>(QUARANTINE) > 0 &&
                    (int) env_quarantine_swab_days_distr[day-1][agent_type][risk_class] != NO_QUARANTINE_SWAB;
                if(FLAMEGPU->template getVariable<float>(Y) != INVISIBLE_AGENT_Y || in_quarantine_with_swab)
                    swab(FLAMEGPU);
             }
        }
        else if((int) env_swab_distr[day-1][agent_type] == NO_SWAB && (int) env_quarantine_days_distr[day-1][agent_type][risk_class] != NO_QUARANTINE){
            const unsigned int disease_state = FLAMEGPU->template getVariable<unsigned int>(DISEASE_STATE);
            const unsigned short quarantine = FLAMEGPU->template getVariable<unsigned short>(QUARANTINE);

            if(disease_state == INFECTED && quarantine == 0 && identified_bool != IDENTIFIED && !FLAMEGPU->template getVariable<unsigned short>(JUST_EXITED_FROM_QUARANTINE)){
                if(FLAMEGPU->template getVariable<float>(Y) != INVISIBLE_AGENT_Y){
                    FLAMEGPU->template setVariable<unsigned short>(IDENTIFIED_INFECTED, IDENTIFIED);

                    unsigned short severity = MINOR;
                    const float severity_covid = FLAMEGPU->environment.template getProperty<float, RISK_CLASSES + 1>(VIRUS_SEVERITY, risk_class);
                    float random_severity = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);
                    if(random_severity < severity_covid)
                        severity = MAJOR;
                    FLAMEGPU->template setVariable<unsigned short>(SEVERITY, severity);

                    put_in_quarantine(FLAMEGPU);
                }
            }
        }

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending screening for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Handle external screening.
    */
    template<typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void external_screening(DeviceAPI<MessageBucket, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning external_screening for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
        const unsigned int disease_state = FLAMEGPU->template getVariable<unsigned int>(DISEASE_STATE);
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const int agent_type = FLAMEGPU->template getVariable<int>(AGENT_TYPE);

        auto env_external_screening_first = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_EXTERNAL_SCREENING_FIRST);
        auto env_external_screening_second = FLAMEGPU->environment.template getMacroProperty<float, DAYS, NUMBER_OF_AGENTS_TYPES_PLUS_1>(ENV_EXTERNAL_SCREENING_SECOND);

        unsigned short identified_bool = FLAMEGPU->template getVariable<unsigned short>(IDENTIFIED_INFECTED);

        if(identified_bool != IDENTIFIED && FLAMEGPU->template getVariable<unsigned short>(EXITED_FROM_ENVIRONMENT)){
            float random_external_screening_first = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);
            if(random_external_screening_first < (float) env_external_screening_first[day-1][agent_type]){
                swab(FLAMEGPU);
#if defined(DEBUG) && !defined(ENSEMBLE)
                printf("5,%d,%d,Ending external_screening for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
                return;
            }

            float random_external_screening_second = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);
            if(disease_state == INFECTED && random_external_screening_second < (float) env_external_screening_second[day-1][agent_type]){
                swab(FLAMEGPU);
            }
        }
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending external_screening for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    /**
     * Handle contagion processes.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION flamegpu::AGENT_STATUS contagion_processes(DeviceAPI<MessageIn, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of contagion_processes for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);

        int disease_state = FLAMEGPU->template getVariable<int>(DISEASE_STATE);
        unsigned short incubation_days = FLAMEGPU->template getVariable<unsigned short>(INCUBATION_DAYS);
        unsigned short infection_days = FLAMEGPU->template getVariable<unsigned short>(INFECTION_DAYS);
        unsigned short fatality_days = FLAMEGPU->template getVariable<unsigned short>(FATALITY_DAYS);;
        unsigned short end_of_immunization_days = FLAMEGPU->template getVariable<unsigned short>(END_OF_IMMUNIZATION_DAYS);
        unsigned char infected_contact = FLAMEGPU->template getVariable<unsigned char>(INFECTED_CONTACT);

        auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

        if(disease_state == SUSCEPTIBLE){
            // Contagion through contact
            float contamination_risk = FLAMEGPU->environment.template getProperty<float, RISK_CLASSES + 1>(CONTAMINATION_RISK, risk_class);

            const float contamination_risk_decreased_with_mask = FLAMEGPU->environment.template getProperty<float>(CONTAMINATION_RISK_DECREASED_WITH_MASK);
            const float virus_variant_factor = FLAMEGPU->environment.template getProperty<float>(VIRUS_VARIANT_FACTOR);
            const float area_around_agent = M_PI * RADIUS * RADIUS;

            const int mask_type = FLAMEGPU->template getVariable<int>(MASK_TYPE);

            contamination_risk = (mask_type != NO_MASK) ? contamination_risk * (1 - contamination_risk_decreased_with_mask): contamination_risk;

            // 0.01 because for now we are not cconsidering symptomatic infected agents (otherwise
            // it would be 1/2^t where t is the time since the beginning of the symptoms)
            const float p_contact = infected_contact > 0 ? ((contamination_risk * 0.01) / area_around_agent): 0.0f;

            // Contagion through aerosol
            const float risk_const = FLAMEGPU->environment.template getProperty<float, RISK_CLASSES + 1>(RISK_CONST, risk_class);
            const float quanta_inhaled = FLAMEGPU->template getVariable<float>(QUANTA_INHALED);
            const float p_aerosol = 1 - exp(-(quanta_inhaled / risk_const));

            const float p = p_contact + p_aerosol - (p_contact * p_aerosol);

            const float random = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);

            // See if the agent get the virus
            if(random < p){
#ifdef INCUBATION
                disease_state = EXPOSED;

                incubation_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INCUBATION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INCUBATION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INCUBATION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INCUBATION_DAYS, risk_class * 2 + 1), true));
#else
                disease_state = INFECTED;
                infection_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INFECTION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INFECTION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2 + 1), true));
#ifdef FATALITY
                fatality_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_FATALITY_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_FATALITY_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2 + 1), true));
#endif
#endif
                float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};

                if(agent_pos[1] == INVISIBLE_AGENT_Y)
                    printf("0,%d,%d,%d,%d,%f,%f,%f,%d,-1\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], INVISIBLE_AGENT_Y, agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE));
                else
                    printf("0,%d,%d,%d,%d,%f,%f,%f,%d,%d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], agent_pos[1], agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE), (short) coord2index[(unsigned short)(agent_pos[1]/YOFFSET)][(unsigned short)agent_pos[2]][(unsigned short)agent_pos[0]]);
            }
        }

        FLAMEGPU->template setVariable<float>(QUANTA_INHALED, 0.0f);
        FLAMEGPU->template setVariable<unsigned char>(INFECTED_CONTACT, 0);

        FLAMEGPU->template setVariable<int>(DISEASE_STATE, disease_state);
        FLAMEGPU->template setVariable<unsigned short>(INCUBATION_DAYS, incubation_days);
        FLAMEGPU->template setVariable<unsigned short>(INFECTION_DAYS, infection_days);
        FLAMEGPU->template setVariable<unsigned short>(FATALITY_DAYS, fatality_days);
        FLAMEGPU->template setVariable<unsigned short>(END_OF_IMMUNIZATION_DAYS, end_of_immunization_days);

#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending contagion_processes for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        return ALIVE;
    }

/**
     * Update disease state.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION flamegpu::AGENT_STATUS update_infection(DeviceAPI<MessageIn, MessageOut> *FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of update_infected for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
        const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);

        int disease_state = FLAMEGPU->template getVariable<int>(DISEASE_STATE);
        int disease_state_old = disease_state;
        unsigned short incubation_days = FLAMEGPU->template getVariable<unsigned short>(INCUBATION_DAYS);
        unsigned short infection_days = FLAMEGPU->template getVariable<unsigned short>(INFECTION_DAYS);
        unsigned short fatality_days = FLAMEGPU->template getVariable<unsigned short>(FATALITY_DAYS);
        unsigned short end_of_immunization_days = FLAMEGPU->template getVariable<unsigned short>(END_OF_IMMUNIZATION_DAYS);

        auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

#ifdef INCUBATION
        if(disease_state == EXPOSED){
            if(!incubation_days){
                disease_state = INFECTED;

                infection_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INFECTION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INFECTION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2 + 1), true));
#ifdef FATALITY
                fatality_days =  (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_FATALITY_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_FATALITY_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2 + 1), true));
#endif
            }
            else{
                incubation_days--;
            }
        }
#endif

        if(disease_state == INFECTED){
#ifdef FATALITY
            if(!fatality_days){
                disease_state = DIED;
#if defined(DEBUG) && !defined(ENSEMBLE)
                printf("5,%d,%d,Ending update_infected for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
                return DEAD;
            }
            else{
                fatality_days--;
            }
#endif

            if(!infection_days){
                disease_state = RECOVERED;
#ifdef REINFECTION
                end_of_immunization_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_END_OF_IMMUNIZATION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_END_OF_IMMUNIZATION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_END_OF_IMMUNIZATION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_END_OF_IMMUNIZATION_DAYS, risk_class * 2 + 1), true));
#endif
            }
            else{
                infection_days--;
            }
        }

#ifdef REINFECTION
        if(disease_state == RECOVERED){
            if(!end_of_immunization_days){
                disease_state = SUSCEPTIBLE;
            }
            else{
                end_of_immunization_days--;
            }
        }
#endif

        FLAMEGPU->template setVariable<int>(DISEASE_STATE, disease_state);
        FLAMEGPU->template setVariable<unsigned short>(INCUBATION_DAYS, incubation_days);
        FLAMEGPU->template setVariable<unsigned short>(INFECTION_DAYS, infection_days);
        FLAMEGPU->template setVariable<unsigned short>(FATALITY_DAYS, fatality_days);
        FLAMEGPU->template setVariable<unsigned short>(END_OF_IMMUNIZATION_DAYS, end_of_immunization_days);

        if(disease_state != disease_state_old){
            float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};

            if(agent_pos[1] == INVISIBLE_AGENT_Y)
                printf("0,%d,%d,%d,%d,%f,%f,%f,%d,-1\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], INVISIBLE_AGENT_Y, agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE));
            else
                printf("0,%d,%d,%d,%d,%f,%f,%f,%d,%d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], agent_pos[1], agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE), (short) coord2index[(unsigned short)(agent_pos[1]/YOFFSET)][(unsigned short)agent_pos[2]][(unsigned short)agent_pos[0]]);
        }
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending update_infected for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        return ALIVE;
    }

    /**
     * Handle outside contagion.
    */
    template<typename MessageIn, typename MessageOut>
    FLAMEGPU_DEVICE_FUNCTION void outside_contagion(DeviceAPI<MessageIn, MessageOut>* FLAMEGPU){
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Beginning of outside_contagion for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
        if(FLAMEGPU->template getVariable<int>(DISEASE_STATE) == SUSCEPTIBLE && FLAMEGPU->template getVariable<unsigned short>(EXITED_FROM_ENVIRONMENT) && FLAMEGPU->template getVariable<float>(Y) == INVISIBLE_AGENT_Y){
            const short contacts_id = FLAMEGPU->template getVariable<short>(CONTACTS_ID);
            const unsigned short day = FLAMEGPU->environment.template getProperty<unsigned short>(DAY);
            const float perc_inf = FLAMEGPU->environment.template getProperty<float, DAYS + 1>(PERC_INF, day-1);
            const unsigned short risk_class = FLAMEGPU->template getVariable<unsigned short>(RISK_CLASS);

            auto coord2index = FLAMEGPU->environment.template getMacroProperty<short, FLOORS, ENV_DIM_Z, ENV_DIM_X>(COORD2INDEX);

            float random = cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_UNIFORM_0_1_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], UNIFORM, contacts_id, 0.0f, 1.0f, false);
            if(random < perc_inf){
                auto counters = FLAMEGPU->environment.template getMacroProperty<unsigned int, NUM_COUNTERS>(COUNTERS);

                counters[NUM_INFECTED_OUTSIDE]++;

                if(FLAMEGPU->template getVariable<unsigned short>(DAY_GENERATED) != day){
#ifdef INCUBATION
                    FLAMEGPU->template setVariable<int>(DISEASE_STATE, EXPOSED);

                    unsigned short incubation_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INCUBATION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INCUBATION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INCUBATION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INCUBATION_DAYS, risk_class * 2 + 1), true));
                    FLAMEGPU->template setVariable<unsigned short>(INCUBATION_DAYS, incubation_days);
#else
                    FLAMEGPU->template setVariable<int>(DISEASE_STATE, INFECTED);
                    unsigned short infection_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INFECTION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INFECTION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2>(MEAN_INFECTION_DAYS, risk_class * 2 + 1), true));
#endif

                }
                else{
                    FLAMEGPU->template setVariable<int>(DISEASE_STATE, INFECTED);
                    unsigned short infection_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_INFECTION_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_INFECTION_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_INFECTION_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2>(MEAN_INFECTION_DAYS, risk_class * 2 + 1), true));
                }

#ifdef FATALITY
                unsigned short fatality_days = (unsigned short) round(cuda_pedestrian_rng(FLAMEGPU, PEDESTRIAN_FATALITY_DISTR_IDX, cuda_pedestrian_states[FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX)], FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES + 1>(MEAN_FATALITY_DAYS_DISTR, risk_class), contacts_id, (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2), (float) FLAMEGPU->environment.template getProperty<unsigned short, RISK_CLASSES * 2 + 1>(MEAN_FATALITY_DAYS, risk_class * 2 + 1), true));
                FLAMEGPU->template setVariable<unsigned short>(FATALITY_DAYS, fatality_days);
#endif
                float agent_pos[3] = {FLAMEGPU->template getVariable<float>(X), FLAMEGPU->template getVariable<float>(Y), FLAMEGPU->template getVariable<float>(Z)};

                if(agent_pos[1] == INVISIBLE_AGENT_Y)
                    printf("0,%d,%d,%d,%d,%f,%f,%f,%d,-1\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], INVISIBLE_AGENT_Y, agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE));
                else
                    printf("0,%d,%d,%d,%d,%f,%f,%f,%d,%d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID), FLAMEGPU->template getVariable<int>(AGENT_TYPE), agent_pos[0], agent_pos[1], agent_pos[2], FLAMEGPU->template getVariable<int>(DISEASE_STATE), (short) coord2index[(unsigned short)(agent_pos[1]/YOFFSET)][(unsigned short)agent_pos[2]][(unsigned short)agent_pos[0]]);
            }
        }
#if defined(DEBUG) && !defined(ENSEMBLE)
        printf("5,%d,%d,Ending outside_contagion for agent with id %d\n", FLAMEGPU->environment.template getProperty<unsigned short>(RUN_IDX), FLAMEGPU->getStepCounter(), FLAMEGPU->template getVariable<short>(CONTACTS_ID));
#endif
    }

    FLAMEGPU_DEVICE_FUNCTION unsigned char findLeftmostIndex(const double target, const double *env_events_cdf, const short num_events) {
        int left = 0;
        int right = num_events - 1;

        if (target > env_events_cdf[1])
            return left;

        if (target <= env_events_cdf[right])
            return right;

        while (left <= right) {
            int mid = left + (right - left) / 2;

            double upper = env_events_cdf[mid];
            double lower = env_events_cdf[mid + 1];

            if (target <= upper && target > lower) {
                return mid;
            } else if (target > upper) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }

        return left;
    }
}
#endif //_DEVICE_FUNCTIONS_CUH_