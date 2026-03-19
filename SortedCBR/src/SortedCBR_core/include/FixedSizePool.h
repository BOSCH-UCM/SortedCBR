#pragma once

#include <vector>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

#include <assert.h>

/**
 * @brief esta clase gestiona una pool de memoria a la que pedir y liberar buffers de cantidades fijas
 * el objetivo de esta clase es evitar la perdida de memoria por alineamiento y dar memoria no alineada, aprovechando mejor 
 * la memoria. 
 * 
 * TODO: cuando se testee el funcionamiento separar en .h y .cpp
 * 
 */
class FixedSizePool {
public:

    /**
     * @brief crea la pool y reserva el primer bloque grande de memoria
     * 
     * @param bufferSize size de los elementos que se van a solicitar de esta pool
     * @param blockSize size de los bloques grandes que se van a usar para gestionar la pool
     */
    FixedSizePool(size_t bufferSize, size_t blockSize = 1024 * 16) //el size default son 16 KBs
        : 
        _bufferSize(bufferSize), 
        _blockSize(blockSize),
        _offset(0) //el offset debe empeazar en 0 
    {
        assert(_blockSize > _bufferSize && "Block size debe ser mayor que buffer size");
        allocateBlock();

    }

    /**
     * @brief libera toda la memoria de la pool
     * 
     */
    ~FixedSizePool() {

        //liberamos todos los bloques grandes directamente
        for (auto& blk : _blocks) {

            std::free(blk.ptr);
        }
    }

    /**
     * @brief reseva memoria
     * 
     * @return un puntero de size _bufferSize de memoria reservada
     */
    uint8_t* alloc() {
        
        // intentar usar la freeList
        if (!_freelist.empty()) {

            uint8_t* p = _freelist.back();
            _freelist.pop_back();
            
            return p;
        }

        //  si nos pasamos del bloque , pedimos otro bloque
        if (_blocks.empty() ||
            _offset + _bufferSize > _blocks.back().size) {
            
            allocateBlock();
        }

        // pedir memoria en el ultimo bloque que tengamos (el actual)
        uint8_t* p = _blocks.back().ptr + _offset;
        _offset += _bufferSize;
        
        return p;
    }

    /**
     * @brief libera la memoria del puntero indicado, a partir de entonces se podra volver a usar para nuevas reservas de memoria
     * 
     * @param p puntero , debe ser un puntero valido reservado previamente 
     */
    void free(uint8_t* p) {

        // verificar que pertenece a algún bloque
        bool valid = false;

        for (auto& blk : _blocks) {
            if (p >= blk.ptr && p <= blk.ptr + blk.size - _bufferSize) {
                valid = true;
                break;
            }
        }
        
        assert(valid && "Intentando liberar puntero que no pertenece a ningún bloque");
        
        //agregar el puntero a la freeList
        _freelist.push_back(p);
        
        // liberar bloques enteros vacíos
        cleanupBlocks();
    }

private:

    /**
     * @brief struct auxiliar para gestionar los bloques grandes
     * 
     * TODO: quitar size y gestionar directamente con uint8_t ptr
     */
    struct Block {
        uint8_t* ptr;
        size_t size;
    };

    size_t _bufferSize;           // size fijo de cada buffer
    size_t _blockSize;            // size de cada bloque grande
    size_t _offset;               // offset del bloque activo, posicion actual del puntero para dar memoria
    std::vector<Block> _blocks;   // vector de bloques grandes
    std::vector<uint8_t*> _freelist; // vector de buffers libres


    /**
     * @brief reserva memoria para un bloque grande y lo agrega al final
     * 
     */
    void allocateBlock() {


        uint8_t* mem = static_cast<uint8_t*>(std::malloc(_bufferSize));
        
        _blocks.push_back({ mem, _bufferSize });
        _offset = 0;
    }

    /**
     * @brief intenta liberar los bloques que esten completamente sin usarse
     * 
     * Solo se puede liberar un bloque a la vez (si se llama siempre despues de cada free)
     * Si se libera un bloque que no es el ultimo, el offset se conserva
     * Si se libera el ultimo bloque, el offset debe ponerse en un valor mayor a _blockSize para que se reserve otro la proxima vez
     * Se podria llevar la cuenta de los free dentro de cada bloque para mejorar la gestion
     * 
     */
    void cleanupBlocks() {

        if (_blocks.empty()) return;

        size_t buffersInBlock = _blockSize / _bufferSize;

        // Comprobacion rapida: si freelist < buffersInBlock, no se puede eliminar
        if (_freelist.size() < buffersInBlock) return;

        // Recorrer todos los bloques desde el principio
        for (auto it = _blocks.begin(); it != _blocks.end(); ++it) {
            
            Block& blk = *it;

            // Contar cuántos buffers de este bloque están en freelist
            size_t count = std::count_if(_freelist.begin(), _freelist.end(),
                [&](uint8_t* p) { return p >= blk.ptr && p < blk.ptr + blk.size; });

            if (count == buffersInBlock) {

                //liberamos la memoria del bloque
                std::free(blk.ptr);

                // eliminar del vector de bloques
                bool isLastBlock = (&blk == &_blocks.back());
                it = _blocks.erase(it); // devuelve iterador al siguiente

                // eliminar del freelist los punteros de este bloque
                _freelist.erase(std::remove_if(_freelist.begin(), _freelist.end(),
                    [&](uint8_t* p) { return p >= blk.ptr && p < blk.ptr + blk.size; }),
                    _freelist.end());

                // actualizar offset solo si era el ultimo bloque
                if (isLastBlock) {
                    _offset = _blockSize + 1; // forzar creación de nuevo bloque en proxima alloc
                }

                break; // solo eliminamos un bloque por llamada
            }
        }
    }


};
