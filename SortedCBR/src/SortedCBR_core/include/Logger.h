#pragma once
#include <iostream>

// Configuración de nivel de log global

enum class SCBR_LogLevel
{
    Error = 0,
    Warning, // 1
    Info, // 2
    Debug // 3
};

#ifndef NDEBUG
constexpr SCBR_LogLevel SCBR_CURRENT_LOG_LEVEL = SCBR_LogLevel::Debug;
#else
constexpr SCBR_LogLevel SCBR_CURRENT_LOG_LEVEL = SCBR_LogLevel::Info;
#endif

// Colores ANSI

#define SCBR_COLOR_RESET   "\033[0m"
#define SCBR_COLOR_RED     "\033[31m"
#define SCBR_COLOR_YELLOW  "\033[33m"


// Macro interna base (el resto de macros usan esta)

//envuelto dentro de do {} while (0), para evitar errores de sintaxis 
#define SCBR_LOG_IMPL(stream, level, prefix, color, flushFlag, x)           \
    do {                                                                    \
        if (level <= SCBR_CURRENT_LOG_LEVEL)                                \
        {                                                                   \
            stream << color << prefix << x << SCBR_COLOR_RESET << '\n';     \
            if (flushFlag)                                                  \
            {                                                               \
                stream.flush();                                             \
            }                                                               \
        }                                                                   \
    } while(0)


// Macros de log 

#define SCBR_ERROR_LOG(x) SCBR_LOG_IMPL(std::cerr, SCBR_LogLevel::Error,   "[ERROR] ", SCBR_COLOR_RED,    true,  x) //solo hacemos flush en error 
#define SCBR_WARN_LOG(x)  SCBR_LOG_IMPL(std::cerr, SCBR_LogLevel::Warning, "[WARN ] ", SCBR_COLOR_YELLOW, false, x)
#define SCBR_INFO_LOG(x)  SCBR_LOG_IMPL(std::cout, SCBR_LogLevel::Info,    "[INFO ] ", "",           false, x)



#ifndef NDEBUG
#define SCBR_DEBUG_LOG(x) SCBR_LOG_IMPL(std::cout, SCBR_LogLevel::Debug, "[DEBUG] ", "", false, x)
#else
//envuelto dentro de do {} while (0), para evitar errores de sintaxis 
#define SCBR_DEBUG_LOG(x) do {} while(0)
#endif